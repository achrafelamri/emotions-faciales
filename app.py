from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="Emotions faciales", page_icon=":slightly_smiling_face:")
st.title("Reconnaissance des emotions faciales")
st.caption("Projet Deep Learning - Ecole SupMTI - Achraf ELAMRI")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATHS = {
    "CNN entraine a partir de zero": MODEL_DIR / "cnn_emotions.keras",
    "MobileNetV2 (Transfer Learning)": MODEL_DIR / "mobilenet_emotions.keras",
}
# Meme ordre que les dossiers de FER-2013 (ordre alphabetique)
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LABELS_FR = {
    "angry": "Colere", "disgust": "Degout", "fear": "Peur", "happy": "Joie",
    "neutral": "Neutre", "sad": "Tristesse", "surprise": "Surprise",
}


@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(str(path), compile=False)


@st.cache_resource
def load_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(path)


def detect_faces(gray):
    detector = load_face_detector()
    return detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))


def predict_face(model, gray, box):
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48))
    batch = face.astype(np.float32).reshape(1, 48, 48, 1)
    return model.predict(batch, verbose=0)[0]


selected = st.selectbox("Choisir le modele", list(MODEL_PATHS))
source = st.radio("Source de l'image", ["Webcam", "Charger une photo"], horizontal=True)

if source == "Webcam":
    uploaded = st.camera_input("Prendre une photo avec la webcam")
else:
    uploaded = st.file_uploader("Charger une photo avec un ou plusieurs visages", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Prenez ou chargez une photo pour commencer.")
    st.stop()

try:
    image = Image.open(uploaded).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("Impossible de lire cette image.")
    st.stop()

model_path = MODEL_PATHS[selected]
if not model_path.is_file():
    st.error(f"Modele introuvable : {model_path.name}. Placez le fichier .keras dans le dossier models/.")
    st.stop()

model = load_model(model_path)
rgb = np.asarray(image)
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
faces = detect_faces(gray)

if len(faces) == 0:
    st.image(image, caption="Image fournie", use_container_width=True)
    st.warning("Aucun visage detecte. Essayez une photo de face, bien eclairee.")
    st.stop()

annotated = rgb.copy()
results = []
for i, box in enumerate(faces, start=1):
    proba = predict_face(model, gray, box)
    k = int(np.argmax(proba))
    label = LABELS_FR[CLASSES[k]]
    x, y, w, h = box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 180, 90), 2)
    cv2.putText(annotated, f"{i}: {label}", (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 180, 90), 2)
    results.append((i, label, proba))

st.image(annotated, caption=f"{len(faces)} visage(s) detecte(s)", use_container_width=True)
st.write(f"Modele utilise : **{selected}**")

for i, label, proba in results:
    st.subheader(f"Visage {i} : {label}")
    st.metric("Score du modele", f"{float(proba.max()) * 100:.1f} %")
    st.bar_chart({"Probabilite": {LABELS_FR[c]: float(p) for c, p in zip(CLASSES, proba)}})

st.caption("Ce score n'est pas une garantie de certitude. Une expression ne dit pas toujours ce que la personne ressent.")
