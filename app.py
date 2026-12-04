import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from ultralytics import YOLO

st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🛸",
    layout="centered"
)

# Matches alphabetical class order from training: {0: 'bird', 1: 'drone'}
CLASS_NAMES = ["Bird", "Drone"]
MODELS = {
    "MobileNetV2 (96.74% Test Acc)": "models/mobilenetv2_best.keras",
    "Custom CNN (88.84% Test Acc)": "models/custom_cnn_best.keras",
}
YOLO_PATH = "models/yolov8_best.pt"

@st.cache_resource
def load_classifier(model_path):
    return tf.keras.models.load_model(model_path, compile=False)

@st.cache_resource
def load_detector():
    return YOLO(YOLO_PATH)

st.title("Aerial Object Classification & Detection")
st.markdown("Classify and detect **Birds vs. Drones** in aerial imagery for airspace safety and wildlife monitoring.")

# --- Sidebar Controls ---
st.sidebar.header("Model Settings")
task = st.sidebar.radio(
    "Select Task",
    ["Image Classification", "Object Detection (YOLOv8)"]
)

if task == "Image Classification":
    selected_model_name = st.sidebar.selectbox("Classification Model", list(MODELS.keys()))
else:
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05)

# --- Image Upload ---
uploaded_file = st.file_uploader("Upload an aerial image (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Aerial Image")

    if task == "Image Classification":
        model_path = MODELS[selected_model_name]
        if not os.path.exists(model_path):
            st.error(f"Model file not found: `{model_path}`")
        else:
            with st.spinner("Classifying image..."):
                model = load_classifier(model_path)
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized, dtype=np.float32) / 255.0
                img_batch = np.expand_dims(img_array, axis=0)

                prob_drone = float(model.predict(img_batch, verbose=0)[0][0])
                if prob_drone >= 0.5:
                    label, confidence = CLASS_NAMES[1], prob_drone
                else:
                    label, confidence = CLASS_NAMES[0], 1.0 - prob_drone

            st.subheader(f"Prediction: **{label}**")
            st.progress(confidence)
            col1, col2 = st.columns(2)
            col1.metric("Predicted Class", label)
            col2.metric("Confidence", f"{confidence * 100:.2f}%")

    else:
        if not os.path.exists(YOLO_PATH):
            st.error(f"YOLOv8 weights not found: `{YOLO_PATH}`")
        else:
            with st.spinner("Detecting objects with YOLOv8..."):
                detector = load_detector()
                results = detector.predict(image, conf=conf_threshold)
                annotated_rgb = results[0].plot()[:, :, ::-1]

            st.image(annotated_rgb, caption="YOLOv8 Bounding-Box Detections")

            boxes = results[0].boxes
            if len(boxes) == 0:
                st.warning("No birds or drones detected at this threshold. Try lowering the confidence slider.")
            else:
                st.success(f"Detected **{len(boxes)}** object(s):")
                for idx, box in enumerate(boxes, start=1):
                    cls_id = int(box.cls[0])
                    score = float(box.conf[0])
                    name = detector.names[cls_id].capitalize()
                    st.write(f"{idx}. **{name}** — Confidence: `{score * 100:.2f}%`")
