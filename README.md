# 🌿 Automated Plant Disease Detection

Upload a photo of a tomato, potato or bell pepper leaf to get a likely diagnosis, a Grad-CAM heatmap of where the model looked, and basic care advice.

**Live app:** https://tfexportpyline331insetattrsetattrfuncapinamesattrnames-cc4nh6c.streamlit.app/

## Features

- Photo upload or camera input
- Top five predictions with confidence, and a warning below 70%
- Grad-CAM heatmap with adjustable strength
- Care advice for each condition
- Training curves and per-class scores

## Model

| Item | Detail |
|---|---|
| Base | MobileNetV2 (ImageNet weights, frozen) |
| Head | Global average pooling, Dense 256 (ReLU), Dropout 0.5, Softmax 15 |
| Data | [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease): 16,516 training and 4,122 validation images |
| Input | 224 × 224 RGB, scaled to 0–1 |
| Training | Adam, categorical cross-entropy, up to 10 epochs with early stopping |

## Results (validation split)

| Accuracy | Macro F1 | Weighted F1 |
|---|---|---|
| 90% | 0.89 | 0.90 |

The hardest classes are tomato early blight (F1 0.73) and target spot (F1 0.79).

## Supported classes

- **Bell pepper:** bacterial spot, healthy
- **Potato:** early blight, late blight, healthy
- **Tomato:** bacterial spot, early blight, late blight, leaf mold, septoria leaf spot, spider mites, target spot, yellow leaf curl virus, mosaic virus, healthy

## Run locally

Use Python 3.12.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `plant_disease_mobilenetv2.h5` | Trained model |
| `requirements.txt` | Dependencies |
| `automated_plant_disease.ipynb` | Data exploration, training and evaluation |

## Limitations

- There is no independent test set. The validation images also received random augmentation.
- Real field photos are likely to score lower than PlantVillage images.
- The model always picks one of its 15 classes, even for an unrelated image.
- This is an educational prototype. Confirm any diagnosis or treatment with an agriculture expert.

## Author

Pranjal Singh
