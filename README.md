# Aerial Object Classification & Detection (Bird vs. Drone)

An end-to-end Deep Learning and Computer Vision web application that classifies and detects **Birds vs. Drones** in aerial imagery for airspace surveillance, airport bird-strike prevention, and security monitoring.

## Model Performance Summary

### 1. Image Classification (215 Unseen Test Images)
| Model | Test Accuracy | Drone Precision | Drone Recall | Drone F1-Score | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | 88.84% | 0.9070 | 0.8298 | 0.8667 | 4.92 MB |
| **MobileNetV2 (Fine-Tuned)** | **96.74%** | **0.9780** | **0.9468** | **0.9622** | **20.86 MB** |

### 2. Object Detection (224 Unseen Test Images, 273 Objects)
| Model | Overall mAP@50 | Overall mAP@50-95 | Drone mAP@50 | Bird mAP@50 | Inference Speed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** | **82.38%** | **53.35%** | **90.60%** | **74.10%** | **5.0 ms / img** |

## Project Structure
```text
aerial-object-classification/
|-- app.py                 # Streamlit web app (Classification + YOLOv8 Detection)
|-- models/                # Trained weights (mobilenetv2_best.keras, custom_cnn_best.keras, yolov8_best.pt)
|-- notebooks/             # Kaggle GPU training & evaluation notebooks
|-- reports/               # Confusion matrices, training curves & comparison reports
|-- requirements.txt       # Python dependencies
|-- packages.txt           # Linux system dependency (libgl1) for OpenCV/YOLOv8
+-- README.md
```

## Run Locally
```bash
python3 -m venv venv
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install -r requirements.txt
./venv/bin/python -m streamlit run app.py
```
