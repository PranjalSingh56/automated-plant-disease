"""Plant leaf disease checker: MobileNetV2 + Grad-CAM (PlantVillage, 15 classes).

Run:  streamlit run app.py
Keep the trained model (.keras or .h5) in the same folder as this file.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

HERE = Path(__file__).parent
GREEN, AMBER, RED, GREY = "#2f8f5b", "#d99a1e", "#c2453a", "#9aa5a0"

st.set_page_config(page_title="Leaf Disease Checker", page_icon="🌿", layout="wide")

# ---------- Data taken from the notebook ----------
CLASSES = [
    "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight",
    "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]
# (crop, condition, precision, recall, f1, validation images)
REPORT = [
    ("Pepper", "Bacterial spot", .95, .94, .95, 199), ("Pepper", "Healthy", .96, .98, .97, 295),
    ("Potato", "Early blight", .98, .95, .96, 200), ("Potato", "Late blight", .93, .91, .92, 200),
    ("Potato", "Healthy", .90, .90, .90, 30), ("Tomato", "Bacterial spot", .89, .91, .90, 425),
    ("Tomato", "Early blight", .75, .71, .73, 200), ("Tomato", "Late blight", .93, .86, .89, 381),
    ("Tomato", "Leaf mold", .78, .96, .86, 190), ("Tomato", "Septoria leaf spot", .85, .83, .84, 354),
    ("Tomato", "Spider mites", .88, .88, .88, 335), ("Tomato", "Target spot", .79, .78, .79, 280),
    ("Tomato", "Yellow leaf curl virus", .97, .97, .97, 641), ("Tomato", "Mosaic virus", .94, .84, .89, 74),
    ("Tomato", "Healthy", .93, .96, .94, 318),
]
INFO = {c: (r[0], r[1]) for c, r in zip(CLASSES, REPORT)}
HISTORY = pd.DataFrame({
    "Epoch": range(1, 11),
    "Train accuracy": [.6874, .7991, .8196, .8352, .8445, .8482, .8548, .8579, .8617, .8624],
    "Validation accuracy": [.8304, .8481, .8632, .8743, .8777, .8940, .8894, .8901, .9010, .8792],
    "Train loss": [.9758, .6123, .5348, .4909, .4614, .4561, .4340, .4172, .4056, .4022],
    "Validation loss": [.5153, .4505, .3866, .3679, .3620, .3160, .3285, .3114, .2836, .3316],
})
ADVICE = {
    "Healthy": "No action needed. Keep watering, feeding and checking the leaves regularly.",
    "Bacterial spot": "Remove badly affected leaves, avoid overhead watering and don't work among wet plants. Copper sprays can slow spread.",
    "Early blight": "Remove infected lower leaves, mulch to stop soil splash and rotate crops. Ask about a suitable fungicide.",
    "Late blight": "Act quickly: it spreads fast. Isolate or remove affected plants and contact a local agriculture officer about fungicide.",
    "Leaf mold": "Lower humidity: space plants, ventilate and keep leaves dry. Remove affected leaves.",
    "Septoria leaf spot": "Remove spotted leaves, water at the base and clear plant debris. Ask about a suitable fungicide.",
    "Spider mites": "Check leaf undersides. Spray with water, then use insecticidal soap or a miticide if needed. Fungicides won't help.",
    "Target spot": "Improve airflow, remove affected leaves and debris. Ask about a suitable fungicide.",
    "Yellow leaf curl virus": "There is no cure. Remove infected plants and control whiteflies, which carry the virus.",
    "Mosaic virus": "There is no cure. Remove infected plants, then disinfect hands and tools.",
}


# ---------- Model ----------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    for name in ("plant_disease_mobilenetv2.keras", "plant_disease_mobilenetv2.h5"):
        if (HERE / name).exists():
            return tf.keras.models.load_model(HERE / name, compile=False)
    return None


def class_names():
    """Use class_names.json if present (list, or {index: name}); else the notebook order."""
    path = HERE / "class_names.json"
    if not path.exists():
        return CLASSES
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data[str(i)] for i in range(len(data))]


def preprocess(image):
    # Same as training: 224x224, nearest-neighbour resize, scaled to 0-1
    small = image.resize((224, 224), Image.NEAREST)
    return np.asarray(small, dtype=np.float32)[None] / 255.0


@st.cache_data(show_spinner="Examining the leaf…")
def analyse(x):
    """Return class probabilities and the Grad-CAM map for the top class."""
    model = load_model()
    grad_model = tf.keras.Model(model.inputs, [model.get_layer("out_relu").output, model.output])
    with tf.GradientTape() as tape:
        features, preds = grad_model(x)
        score = preds[:, tf.argmax(preds[0])]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(0, 1, 2))
    cam = tf.nn.relu(features[0] @ weights[..., None])[..., 0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return preds[0].numpy(), cam.numpy()


def overlay(image, cam, strength):
    heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size, Image.BILINEAR)
    h = np.asarray(heat, dtype=np.float32)[..., None] / 255.0
    colour = np.concatenate([np.ones_like(h), 1 - h * 0.9, np.zeros_like(h)], axis=2) * 255  # yellow to red
    alpha = h * strength
    return Image.fromarray(np.uint8(np.asarray(image) * (1 - alpha) + colour * alpha))


def line_chart(columns, title, zero=False):
    data = HISTORY.melt("Epoch", columns, var_name="Series", value_name=title)
    return alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("Epoch:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{title}:Q", scale=alt.Scale(zero=zero)),
        color=alt.Color("Series:N", scale=alt.Scale(range=[GREY, GREEN]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Series", "Epoch", title],
    ).properties(height=300)


# ---------- Page ----------
st.title("🌿 Leaf Disease Checker")
st.caption("Tomato, potato and bell pepper leaves. A MobileNetV2 classifier that shows where it looked.")

model = load_model()
tab_check, tab_perf, tab_about = st.tabs(["Check a leaf", "How accurate is it?", "About"])

with tab_check:
    if model is None:
        st.error("Model file not found. Put plant_disease_mobilenetv2.h5 (or .keras) next to app.py and reload.")
    else:
        source = st.radio("Image source", ["Upload a photo", "Use camera"], horizontal=True)
        file = (st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
                if source == "Upload a photo" else st.camera_input("Photograph one leaf"))
        if file is None:
            st.info("For the best result, photograph a single leaf in even light against a plain background.")
        else:
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            probs, cam = analyse(preprocess(image))
            names = class_names()
            order = np.argsort(probs)[::-1][:5]
            crop, condition = INFO[names[order[0]]]
            confidence = float(probs[order[0]])
            healthy = condition == "Healthy"
            colour = AMBER if confidence < .70 else GREEN if healthy else RED

            st.markdown(
                f"<div style='border-left:8px solid {colour};padding:.4rem 1.2rem;margin:.5rem 0 1rem'>"
                f"<div style='font-size:2rem;font-weight:700'>{crop}: {condition.lower()}</div>"
                f"<div style='font-size:1.1rem'>{confidence:.1%} model confidence</div></div>",
                unsafe_allow_html=True,
            )
            if confidence < .70:
                st.warning("The model is unsure. Retake the photo, or ask an expert before treating the plant.")

            left, right = st.columns(2)
            left.image(image, caption="Your photo", width="stretch")
            strength = right.slider("Heatmap strength", 0.0, 1.0, 0.6)
            right.image(overlay(image, cam, strength), width="stretch",
                        caption="Red areas influenced this result most (Grad-CAM)")

            left, right = st.columns([3, 2])
            with left:
                st.subheader("Top five possibilities")
                top = pd.DataFrame({
                    "Result": [" · ".join(INFO[names[i]]) for i in order],
                    "Probability": probs[order].astype(float),
                    "Top": [i == order[0] for i in order],
                })
                base = alt.Chart(top).encode(
                    y=alt.Y("Result:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1.12]), axis=None),
                )
                bars = base.mark_bar(cornerRadiusEnd=4).encode(
                    color=alt.condition("datum.Top", alt.value(colour), alt.value(GREY)))
                labels = base.mark_text(align="left", dx=5, color=GREY).encode(
                    text=alt.Text("Probability:Q", format=".1%"))
                st.altair_chart(bars + labels, width="stretch")
            with right:
                st.subheader("What to do next")
                st.write(ADVICE[condition])
                st.caption("General guidance only. Confirm the diagnosis and any spray with a local "
                           "agriculture expert, and follow the product label.")

with tab_perf:
    st.write("These figures come from the validation split (4,122 images) recorded in the notebook. "
             "There is no separate test set, and field photos are likely to score lower.")
    a, b, c = st.columns(3)
    a.metric("Validation accuracy", "90%")
    b.metric("Macro F1", "0.89")
    c.metric("Classes", "15")

    a, b = st.columns(2)
    a.subheader("Accuracy by epoch")
    a.altair_chart(line_chart(["Train accuracy", "Validation accuracy"], "Accuracy"), width="stretch")
    b.subheader("Loss by epoch")
    b.altair_chart(line_chart(["Train loss", "Validation loss"], "Loss"), width="stretch")

    st.subheader("Which conditions are hardest?")
    report = pd.DataFrame(REPORT, columns=["Crop", "Condition", "Precision", "Recall", "F1", "Images"])
    report["Name"] = report.Crop + " · " + report.Condition
    st.altair_chart(
        alt.Chart(report).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Name:N", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("F1:Q", title="F1 score (higher is better)", scale=alt.Scale(domain=[0, 1])),
            color=alt.condition("datum.F1 < 0.85", alt.value(AMBER), alt.value(GREEN)),
            tooltip=["Name", "Precision", "Recall", "F1", "Images"],
        ).properties(height=430),
        width="stretch",
    )
    st.dataframe(report.drop(columns="Name"), hide_index=True, width="stretch")

with tab_about:
    st.subheader("How it works")
    st.write("The photo is resized to 224×224 and passed to MobileNetV2, pretrained on ImageNet, with a "
             "new classification head trained on PlantVillage. Grad-CAM then highlights the regions that "
             "pushed the model towards its answer.")
    st.subheader("Limits")
    st.write("The model always picks one of its 15 classes, even for an unrelated picture or another crop. "
             "Confidence is not proof, and a heatmap does not show cause. Use it as a first check only.")
    st.caption("Project by Pranjal Singh")
