<div align="center">

# 🧠 Réseaux de Neurones Artificiels : ANN & MLP

### Étude expérimentale, implémentation *From Scratch* en NumPy, visualisation et interprétation des résultats

**Filière :** Master IDIA (2026–2027)  
**Faculté des Sciences et Techniques de Tanger (FSTT)**  
**Professeur Encadrant :** Prof. Mostafa EZZIYYANI  
**Dataset :** Breast Cancer Wisconsin (Diagnostic) — UCI Machine Learning Repository (ID : 17)  

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Core-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Preprocessing%20%26%20Metrics-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)

> 📄 **Livrables académiques :** Le rapport scientifique complet (Word / PDF) et la présentation PowerPoint sont disponibles dans le dossier [`report/`](report/).

</div>

---

## 📝 Sommaire Exécutif

1. [Contexte et Problématique](#1-contexte-et-problématique)
2. [Architecture du Dépôt](#2-architecture-du-dépôt)
3. [Préparation des Données et Protocole](#3-préparation-des-données-et-protocole)
4. [Résultats Expérimentaux Clés](#4-résultats-expérimentaux-clés)
5. [Guide d'Installation et d'Exécution](#5-guide-dinstallation-et-dexécution)
6. [Références](#6-références)

---

## 1. Contexte et Problématique

Ce travail individuel explore les mécanismes fondamentaux des **réseaux de neurones artificiels (ANN et MLP)** appliqués à un problème de **classification binaire médicale** : distinguer une tumeur mammaire **Maligne (`1`, classe positive)** d'une tumeur **Bénigne (`0`, classe négative)** à partir de 30 mesures géométriques de noyaux cellulaires (569 patientes).

Au-delà de la performance prédictive, l'objectif est d'analyser expérimentalement l'impact de chaque composant :
* **Modèle linéaire sans couche cachée (ANN 1 couche)** vs **Perceptron Multicouche (MLP)** et rôle de la **non-linéarité** (preuve sur XOR et projection PCA 2D).
* Comparaison contrôlée de **5 fonctions d'activation** (`Sigmoid`, `Tanh`, `ReLU`, `Leaky ReLU`, `ELU`).
* Comparaison de **4 initialisations** (`Zeros`, `Random`, `Xavier/Glorot`, `He`) et illustration du **problème de symétrie**.
* Étude des hyperparamètres (`learning rate`, `optimizers`, `batch size`, `epochs`, `seed`) et techniques de régularisation (`L1`, `L2`, `Dropout`, `Early Stopping`).
* Identification des régimes d'**Underfitting**, **Bon ajustement** et **Overfitting**, et évaluation finale par **Matrice de confusion**, **Courbe ROC** et **Courbe Precision–Recall**.

---

## 2. Architecture du Dépôt

Cliquez directement sur les fichiers ci-dessous pour naviguer dans le projet :

* **Notebook principal exécutable :** [`projet_ann_mlp.ipynb`](projet_ann_mlp.ipynb)
* **Statistiques du dictionnaire des features :** [`dictionnaire_features_stats.csv`](dictionnaire_features_stats.csv)
* **Dépendances Python :** [`requirements.txt`](requirements.txt)
* **Dossier des figures générées :** [`figures/`](figures/)
* **Rapports et présentation :** [`report/`](report/)
* **Notre dataset :** [`data/breast_cancer.csv`](data/breast_cancer.csv)

```text
devoir_ann_mlp/
│
├── data/breast_cancer.csv
├── projet_ann_mlp.ipynb                <- Notebook complet (EDA, moteur NumPy, Parties A à F)
├── dictionnaire_features_stats.csv     <- Statistiques min/max et corrélation des 30 features
├── requirements.txt                    <- Dépendances Python nécessaires à l'exécution
├── README.md                           <- Documentation principale du projet
│
├── figures/                            <- 16 figures haute résolution exportées automatiquement
│   ├── 01_repartition_classes.png
│   ├── 02_exploration_features.png
│   ├── 03_top10_correlations.png
│   ├── 04_ann_1couche_loss.png
│   ├── 05_comparaison_activations.png
│   ├── 06_initialisations.png
│   ├── 07_learning_rates.png
│   ├── 08_optimizers.png
│   ├── 09_batch_size.png
│   ├── 10_xor_non_linearite.png
│   ├── 11_frontieres_pca_2d.png
│   ├── 12_underfit_goodfit_overfit.png
│   ├── 13_regularisation.png
│   ├── 14_matrice_confusion.png
│   ├── 15_courbe_roc.png
│   └── 16_courbe_pr.png
│
└── report/                             <- Rapport scientifique (Word/PDF) et Support PPT
```

---

## 3. Préparation des Données et Protocole

* **Qualité des données :** `569` observations, `30` variables explicatives numériques, **0 valeur manquante**, **0 doublon**.
* **Répartition des classes :** `357` cas Bénins (`62.7 %`) et `212` cas Malins (`37.3 %`).
* **Découpage stratifié (70 % / 15 % / 15 %) avec `seed = 42` :**
  * **Train :** `398` lignes (`70 %`) — apprentissage des poids.
  * **Validation :** `85` lignes (`15 %`) — réglage des hyperparamètres et choix du modèle.
  * **Test :** `86` lignes (`15 %`) — évaluation finale stricte sur données jamais vues.
* **Normalisation sans *Data Leakage* :** `StandardScaler` ajusté **uniquement** sur `X_train`, puis appliqué à `X_val` et `X_test`.

---

## 4. Résultats Expérimentaux Clés

### Partie A — ANN à une seule couche `[30, 1]` *(31 paramètres)*
* **Loss finale :** Train = `0.0683` | Validation = `0.0689`
* **Accuracy :** Train = `97.99 %` | Validation = `97.65 %` | Test = `100.00 %`

### Partie B — Comparaison des 5 fonctions d'activation *(sur Test, `[30, 16, 1]`, SGD `lr=0.05`)*

| Activation | Loss (Test) | Accuracy | Precision | Recall | F1-score | AUC | Durée (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sigmoid` | `0.0483` | `0.9884` | `1.0000` | `0.9688` | `0.9841` | `1.0000` | `0.1185` |
| `tanh` | `0.0399` | `0.9884` | `1.0000` | `0.9688` | `0.9841` | `1.0000` | `0.1161` |
| `relu` | `0.0463` | `0.9884` | `1.0000` | `0.9688` | `0.9841` | `0.9988` | **`0.0998`** |
| `leaky_relu` | `0.0461` | `0.9884` | `1.0000` | `0.9688` | `0.9841` | `0.9988` | `0.1100` |
| **`elu`** | **`0.0383`** | `0.9884` | `1.0000` | `0.9688` | `0.9841` | **`1.0000`** | `0.1366` |

### Partie D — Comparaison des architectures *(Adam `lr=0.001`, 120 époques)*

| Architecture | Nb paramètres | Loss Validation | Score Test (Acc) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| `[30, 1]` | `31` | `0.0846` | `1.0000` | Modèle linéaire simple |
| **`[30, 8, 1]`** | **`257`** | **`0.0744`** | `0.9767` | **Meilleure généralisation en validation** |
| `[30, 16, 1]` | `513` | `0.1235` | `0.9884` | Bon équilibre capacité/simplicité |
| `[30, 32, 16, 1]` | `1537` | `0.2544` | `1.0000` | Début de sur-apprentissage en validation |
| `[30, 64, 32, 16, 1]` | `4609` | `0.3203` | `0.9884` | Trop de paramètres pour 398 exemples |

### Partie F — Évaluation finale du modèle retenu (`[30, 8, 1]`, `ELU`, `He`, `Adam lr=0.001`, `L2=0.2`, `Early Stopping`)

| Métrique sur Test (`N = 86`) | Valeur |
| :--- | :---: |
| **Matrice de confusion** | `TN = 54`, `FP = 0`, `FN = 1`, `TP = 31` |
| **Accuracy** | **`98.84 %`** |
| **Precision** | **`100.00 %`** |
| **Recall (Sensibilité)** | **`96.88 %`** |
| **Specificity** | **`100.00 %`** |
| **F1-score** | **`98.41 %`** |
| **ROC AUC / PR AUC (AP)** | **`1.0000` / `1.0000`** |

---

## 5. Guide d'Installation et d'Exécution

### Prérequis
* Python `3.10` ou supérieur
* Environnement virtuel recommandé (`venv`)

### Étapes pour reproduire les résultats

```bash
# 1. Cloner le dépôt
git clone [<URL_DE_VOTRE_DEPOT_GITHUB>](https://github.com/ayadiyassib/Devoir-R-seaux-de-neurones-artificiels-ANN-et-MLP.git)
cd devoir_ann_mlp

# 2. Créer et activer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Sous Linux / macOS
# venv\Scripts\activate         # Sous Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer Jupyter Notebook (ou ouvrir projet_ann_mlp.ipynb dans VS Code)
jupyter notebook projet_ann_mlp.ipynb
```

Exécutez ensuite toutes les cellules dans l'ordre (`Run All`). Toutes les figures seront régénérées automatiquement dans `figures/` avec `SEED = 42`.

---

## 6. Références

* Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. [Lien UCI (ID: 17)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
* Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
* Support de cours et consignes du module *Réseaux de Neurones Artificiels (ANN & MLP)* — Prof. Mostafa EZZIYYANI, Master IDIA (FSTT).
