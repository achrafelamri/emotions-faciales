# Reconnaissance des émotions faciales par Deep Learning

Projet de Deep Learning, Master IASS (Hybride), SupMTI Rabat.
Professeur : Abdessamad EL RHARRAS. Étudiant : Achraf ELAMRI.

L'application reconnaît l'émotion d'un visage parmi 7 classes : colère, dégoût, peur, joie, neutre, tristesse et surprise.
Nous comparons deux approches : un CNN entraîné à partir de zéro et MobileNetV2 pré-entraîné sur ImageNet (Transfer Learning).
Les visages sont d'abord détectés avec OpenCV, puis classés par le modèle choisi dans une application Streamlit qui accepte
une photo ou la webcam.

## Contenu du dépôt

```
emotions-faciales/
|-- Projet_Emotions_Faciales.ipynb   notebook Colab (données, entraînement, évaluation, export)
|-- app.py                           application Streamlit (photo ou webcam)
|-- requirements.txt
|-- models/
|   |-- cnn_emotions.keras
|   `-- mobilenet_emotions.keras
`-- captures/                        courbes, matrices de confusion, captures de l'application
```

## Données

Dataset FER-2013 (Kaggle, `msambare/fer2013`) : visages en niveaux de gris de 48 x 48 pixels, environ 28 700 images
d'entraînement et 7 200 images de test, réparties en 7 émotions. 15 % du dossier `train/` sert de validation.
Les classes sont déséquilibrées (très peu d'images « disgust »), nous utilisons donc des poids de classes.

## Pipeline

1. Détection du visage avec le classifieur Haar d'OpenCV.
2. Découpage du visage, passage en niveaux de gris et redimensionnement en 48 x 48.
3. Prédiction de l'émotion par le CNN ou par MobileNetV2.
4. Affichage du cadre, de l'émotion prédite et des probabilités des 7 classes.

## Entraînement

Ouvrir `Projet_Emotions_Faciales.ipynb` dans Google Colab, activer le GPU
(Exécution > Modifier le type d'exécution > GPU) puis exécuter toutes les cellules.
Les deux fichiers `.keras` sont téléchargés à la fin ; il faut les placer dans `models/`.

## Lancer l'application

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Résultats

| Modèle | Accuracy test | Temps d'entraînement |
|---|---|---|
| CNN à partir de zéro | à compléter | à compléter |
| MobileNetV2 | à compléter | à compléter |

## Limites

FER-2013 contient des images de faible résolution et parfois ambiguës, même pour une personne.
Le modèle se trompe plus souvent sur les émotions proches (peur et tristesse, colère et dégoût), sur les visages de profil
ou mal éclairés. Une expression du visage ne correspond pas toujours à ce que la personne ressent réellement.
