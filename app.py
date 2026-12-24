from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="Emotions faciales", page_icon=":slightly_smiling_face:")
st.title("Reconnaissance des emotions faciales")
st.caption("Projet Deep Learning - Ecole SupMTI - Achraf ELAMRI")

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_FILES = {
    "EfficientNetB0 v2 (Transfer Learning)": "effnet_emotions.keras",
    "CNN v2 (entraine a partir de zero)": "cnn_v2_emotions.keras",
    "CNN version 1": "cnn_emotions.keras",
    "MobileNetV2 version 1": "mobilenet_emotions.keras",
}
ENSEMBLE = "Ensemble EfficientNetB0 v2 + CNN v2"
# Meme ordre que les dossiers de FER-2013 (ordre alphabetique)
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
LABELS_FR = {
    "angry": "Colere", "disgust": "Degout", "fear": "Peur", "happy": "Joie",
    "neutral": "Neutre", "sad": "Tristesse", "surprise": "Surprise",
}
NEUTRAL = CLASSES.index("neutral")


def trouver(nom):
    # Accepte aussi les copies renommees par le navigateur, ex. "effnet_emotions (1).keras"
    exact = MODEL_DIR / nom
    if exact.is_file():
        return exact
    copies = sorted(MODEL_DIR.glob(nom.replace(".keras", "*.keras")))
    return copies[0] if copies else None


def facteur_par_defaut():
    f = MODEL_DIR / "facteur_neutre.txt"
    try:
        return float(f.read_text().strip())
    except (OSError, ValueError):
        return 0.9


@st.cache_resource
def load_model(name):
    return tf.keras.models.load_model(str(trouver(name)), compile=False)


@st.cache_resource
def load_face_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(gray):
    return load_face_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))


def crop_face(gray, box, marge=0.15):
    # Le detecteur coupe tres serre ; les visages de FER-2013 ont un peu de marge autour
    x, y, w, h = box
    dx, dy = int(w * marge), int(h * marge)
    x0, y0 = max(x - dx, 0), max(y - dy, 0)
    x1, y1 = min(x + w + dx, gray.shape[1]), min(y + h + dy, gray.shape[0])
    return cv2.resize(gray[y0:y1, x0:x1], (48, 48), interpolation=cv2.INTER_AREA)


def predict(models_list, face):
    # Prediction moyenne image + miroir (test-time augmentation), puis moyenne des modeles
    batch = np.stack([face, face[:, ::-1]]).astype(np.float32)[..., None]
    probas = [m.predict(batch, verbose=0).mean(axis=0) for m in models_list]
    return np.mean(probas, axis=0)


def ajuster_neutre(proba, facteur):
    p = proba.copy()
    p[NEUTRAL] *= facteur
    return p / p.sum()


disponibles = [n for n, f in MODEL_FILES.items() if trouver(f)]
choix = disponibles.copy()
if all(trouver(MODEL_FILES[n]) for n in list(MODEL_FILES)[:2]):
    choix.insert(0, ENSEMBLE)
if not choix:
    st.error("Aucun modele trouve dans le dossier models/.")
    st.stop()

selected = st.selectbox("Choisir le modele", choix)
with st.expander("Reglages"):
    corriger = st.checkbox("Corriger le biais vers la classe neutre", value=True)
    facteur = st.slider("Facteur applique a la probabilite neutre", 0.3, 1.0, facteur_par_defaut(), 0.05)
    st.caption("Dans FER-2013 beaucoup de visages tristes ou en colere sont classes neutres. "
               "Le facteur a ete choisi sur la validation dans le notebook.")

source = st.radio("Source de l'image", ["Webcam", "Charger une photo"], horizontal=True)
if source == "Webcam":
    uploaded = st.camera_input("Prendre une photo avec la webcam")
    st.caption("Astuce : visage de face, bien eclaire, et une expression bien marquee.")
else:
    uploaded = st.file_uploader("Charger une photo avec un ou plusieurs visages", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Prenez ou chargez une photo pour commencer.")
    st.stop()

try:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("Impossible de lire cette image.")
    st.stop()

if selected == ENSEMBLE:
    modeles = [load_model(MODEL_FILES[n]) for n in list(MODEL_FILES)[:2]]
else:
    modeles = [load_model(MODEL_FILES[selected])]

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
    proba = predict(modeles, crop_face(gray, box))
    if corriger:
        proba = ajuster_neutre(proba, facteur)
    k = int(np.argmax(proba))
    label = LABELS_FR[CLASSES[k]]
    x, y, w, h = box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 180, 90), 2)
    cv2.putText(annotated, f"{i}: {label}", (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 180, 90), 2)
    results.append((i, label, proba))

st.image(annotated, caption=f"{len(faces)} visage(s) detecte(s)", use_container_width=True)
st.write(f"Modele utilise : **{selected}**")

for i, label, proba in results:
    st.subheader(f"Visage {i} : {label}")
    top = np.argsort(proba)[::-1][:3]
    cols = st.columns(3)
    for col, k in zip(cols, top):
        col.metric(LABELS_FR[CLASSES[k]], f"{proba[k] * 100:.1f} %")
    st.bar_chart({"Probabilite": {LABELS_FR[c]: float(p) for c, p in zip(CLASSES, proba)}})

st.caption("Ce score n'est pas une garantie de certitude. Une expression ne dit pas toujours ce que la personne ressent.")
