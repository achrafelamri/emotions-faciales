# Reconnaissance des émotions faciales par Deep Learning

Projet de Deep Learning, Master IASS (Hybride), SupMTI Rabat. Professeur : Abdessamad EL RHARRAS. Étudiant : Achraf ELAMRI.

**Démo en ligne : https://emotions-faciales-elamri.streamlit.app**

L'application reconnaît l'émotion d'un visage parmi 7 classes : colère, dégoût, peur, joie, neutre, tristesse et surprise. Les visages sont d'abord détectés avec OpenCV, puis classés par un réseau de neurones dans une application Streamlit qui accepte une photo ou la webcam.

Le projet a été fait en deux versions. La version 1 comparait un petit CNN et MobileNetV2 (environ 53 %). En testant l'application, la joie était bien reconnue mais la tristesse et la colère sortaient presque toujours « neutre ». La version 2 corrige ce problème et atteint 68,6 % sur le test officiel de FER-2013, c'est-à-dire un peu au-dessus du niveau humain estimé pour ce dataset (environ 65 %).

## Contenu du dépôt

```
emotions-faciales/
|-- Projet_Emotions_Faciales.ipynb      version 1 : CNN simple et MobileNetV2
|-- Projet_Emotions_Faciales_v2.ipynb   version 2 : CNN v2, EfficientNetB0, ensemble, correction neutre
|-- Entrainement_CNN_v2.ipynb           réentraînement du CNN v2 seul
|-- app.py                              application Streamlit (photo ou webcam)
|-- requirements.txt
|-- models/                             modèles .keras et facteur neutre
`-- captures/                           courbes, matrices de confusion, captures de l'application
```

## Données

Dataset FER-2013 (Kaggle, `msambare/fer2013`) : visages en niveaux de gris de 48 x 48 pixels, environ 28 700 images d'entraînement et 7 178 images de test, réparties en 7 émotions. 15 % du dossier `train/` sert de validation. Les classes sont déséquilibrées (très peu d'images « disgust », beaucoup de « happy »).

## Pipeline

1. Détection du visage avec le classifieur Haar d'OpenCV.
2. Découpage du visage avec une marge de 15 % (comme les images de FER-2013), passage en niveaux de gris et redimensionnement en 48 x 48.
3. Prédiction sur l'image et sur son miroir, puis moyenne (test-time augmentation).
4. Légère baisse de la probabilité « neutre » (facteur 0,9 choisi sur la validation), puis affichage du cadre, de l'émotion et du top 3.

## Ce qui change dans la version 2

- **CNN v2** : 4 blocs de convolution (64, 128, 256, 512 filtres) avec BatchNorm et Dropout, au lieu de 3 blocs plus petits.
- **EfficientNetB0** en 112 x 112, pré-entraîné sur ImageNet, entièrement fine-tuné (les BatchNorm restent figées).
- **Label smoothing** (0,1) à la place des poids de classes, et une augmentation plus forte (rotation, zoom, translation, contraste, miroir).
- **Ensemble** des deux modèles et **test-time augmentation**.
- **Correction du biais neutre** : dans FER-2013, beaucoup de visages tristes ou en colère sont classés neutres. Le facteur appliqué à la probabilité neutre est choisi sur la validation, jamais sur le test.

## Résultats

Entraînement sur Google Colab (GPU T4), jeu de test officiel de FER-2013 (7 178 images).

| Modèle | Paramètres | Temps | Accuracy test | F1 macro |
|---|---|---|---|---|
| CNN v1 | 322 599 | 11,7 min | 52,5 % | - |
| MobileNetV2 v1 | 2 266 951 | 14,7 min | 53,1 % | - |
| CNN v2 | 4 823 879 | 29,1 min | 65,0 % | 0,607 |
| EfficientNetB0 v2 (112 px) | 4 058 538 | 25,1 min | 66,9 % | 0,644 |
| **Ensemble v2 + correction neutre** | - | - | **68,6 %** | **0,655** |

F1-score par émotion de l'ensemble v2 :

| Émotion | Précision | Rappel | F1 |
|---|---|---|---|
| Colère (angry) | 0,583 | 0,643 | 0,611 |
| Dégoût (disgust) | 0,758 | 0,450 | 0,565 |
| Peur (fear) | 0,569 | 0,468 | 0,513 |
| Joie (happy) | 0,891 | 0,889 | 0,890 |
| Neutre (neutral) | 0,635 | 0,672 | 0,653 |
| Tristesse (sad) | 0,545 | 0,595 | 0,569 |
| Surprise (surprise) | 0,814 | 0,762 | 0,787 |

Le gain le plus important vient de la résolution (112 x 112 pour EfficientNetB0) et du réseau plus profond : les modèles voient mieux les sourcils et la forme de la bouche, ce qui sépare la tristesse et la colère d'un visage neutre. En version 1, le CNN ne retrouvait que 13 % des images de peur et classait un tiers des visages tristes comme neutres ; en version 2, le rappel monte à 60 % pour la tristesse et 64 % pour la colère. La joie et la surprise restent les émotions les mieux reconnues, la peur la plus difficile (souvent confondue avec la tristesse et la surprise).

La correction du biais neutre apporte peu sur le test (68,45 % sans, 68,61 % avec), mais elle aide en webcam, où les expressions sont souvent plus discrètes que dans le dataset. Le facteur est réglable dans l'application.

## Entraînement

Ouvrir `Projet_Emotions_Faciales_v2.ipynb` dans Google Colab, activer le GPU (Exécution > Modifier le type d'exécution > GPU T4) puis exécuter toutes les cellules (environ 1 heure). Les fichiers `.keras` et `facteur_neutre.txt` sont téléchargés à la fin ; il faut les placer dans `models/`.

## Lancer l'application en local

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Limites

FER-2013 contient des images de faible résolution et parfois ambiguës, même pour une personne. Les modèles se trompent plus souvent sur les émotions proches (peur et tristesse, colère et dégoût), sur les visages de profil ou mal éclairés, et sur les expressions très discrètes. Le dataset est aussi déséquilibré (dégoût très rare). Enfin, une expression du visage ne correspond pas toujours à ce que la personne ressent réellement : l'application reconnaît une expression, pas un état intérieur.
