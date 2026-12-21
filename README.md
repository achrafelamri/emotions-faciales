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

Entraînement sur Google Colab (GPU T4), jeu de test officiel de FER-2013 (7 178 images).

| Modèle | Paramètres | Epochs | Temps | Accuracy test |
|---|---|---|---|---|
| CNN à partir de zéro | 322 599 | 41 | 11,7 min | 52,5 % |
| MobileNetV2 (Transfer Learning) | 2 266 951 | 40 (10 + 30 de fine-tuning) | 14,7 min | 53,1 % |

F1-score par émotion :

| Émotion | CNN | MobileNetV2 |
|---|---|---|
| Colère (angry) | 0,371 | 0,445 |
| Dégoût (disgust) | 0,298 | 0,326 |
| Peur (fear) | 0,184 | 0,382 |
| Joie (happy) | 0,792 | 0,741 |
| Neutre (neutral) | 0,543 | 0,493 |
| Tristesse (sad) | 0,394 | 0,426 |
| Surprise (surprise) | 0,688 | 0,682 |

Les deux modèles ont presque la même accuracy globale, mais ils ne se trompent pas de la même façon.
La joie et la surprise sont les émotions les mieux reconnues par les deux modèles, car elles ont des signes très visibles
(sourire, bouche et yeux ouverts). La peur est la plus difficile : le CNN n'en retrouve que 13 %, il la confond surtout
avec la neutralité et la tristesse (21 % chacune). MobileNetV2 fait beaucoup mieux sur la peur (36 %) et la colère (54 %),
mais il classe 32 % des images de dégoût comme de la colère. Pour les deux modèles, la tristesse est souvent prise pour
un visage neutre (33 % pour le CNN, 19 % pour MobileNetV2).

Nos scores restent un peu en dessous de ceux qu'on trouve souvent pour FER-2013 (autour de 65 % à 70 %). Les poids de classes
font baisser un peu l'accuracy globale, puisqu'ils poussent le modèle à mieux traiter les classes rares au lieu de tout
miser sur la joie. Plus d'epochs, une résolution plus grande pour MobileNetV2 ou un modèle plus profond devraient améliorer ces résultats.

## Limites

FER-2013 contient des images de faible résolution et parfois ambiguës, même pour une personne.
Le modèle se trompe plus souvent sur les émotions proches (peur et tristesse, colère et dégoût), sur les visages de profil
ou mal éclairés. Une expression du visage ne correspond pas toujours à ce que la personne ressent réellement.
