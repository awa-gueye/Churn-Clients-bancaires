# Prédiction de l'attrition (churn) de clients bancaires

Projet Python, M1 Mathématiques et Apprentissage statistique, Université Paris-Saclay.

## Question traitée

À partir du profil et du comportement d'un client, peut-on identifier ceux qui
risquent de quitter la banque ? Il s'agit d'une classification binaire
supervisée : on construit un score de risque de départ (variable `Exited`,
1 = départ, 0 = maintien) afin de cibler en priorité les clients à retenir.

## Source des données

Jeu "Bank Churn Dataset" d'une compétition Kaggle (données synthétiques générées
à partir d'un jeu réel) :
<https://www.kaggle.com/code/swarooprangle/binary-classification-with-a-bank-churn-dataset>

Seul le fichier `train.csv` est utilisé (le fichier de test Kaggle ne contient
pas la cible). Il n'est pas versionné : le placer dans `data/raw/train.csv`.

| Variable | Description |
|---|---|
| CreditScore | Score de crédit |
| Geography | Pays (France, Spain, Germany) |
| Gender | Genre |
| Age | Âge |
| Tenure | Ancienneté (années) |
| Balance | Solde du compte |
| NumOfProducts | Nombre de produits détenus |
| HasCrCard | Possède une carte de crédit (0/1) |
| IsActiveMember | Membre actif (0/1) |
| EstimatedSalary | Salaire estimé |
| Exited | Cible : le client a quitté la banque (0/1) |

Les colonnes `id`, `CustomerId` et `Surname` sont retirées (non prédictives).

## Organisation du dépôt

```
bank-churn/
  data/raw/          train.csv (non versionné)
  data/processed/    jeux train / validation / test (générés)
  notebooks/         01_exploration, 02_preprocessing, 03_modeling, 04_error_analysis
  src/               config, data_loading, preprocessing, models, evaluation, visualisation
  reports/figures/   graphiques et tableaux produits par les notebooks
  models/            modèles entraînés (générés, non versionnés)
```

## Dépendances

Python 3.12. Les versions des bibliothèques sont fixées dans `requirements.txt`
(pandas, numpy, scikit-learn, imbalanced-learn, xgboost, lightgbm, shap,
matplotlib, seaborn, jupyter).

## Relancer le projet

Depuis la racine du dépôt (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Sous Linux ou macOS, activer avec `source .venv/bin/activate`.

Placer `train.csv` dans `data/raw/`, puis exécuter les notebooks dans l'ordre
(01 à 04) :

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_exploration.ipynb notebooks/02_preprocessing.ipynb notebooks/03_modeling.ipynb notebooks/04_error_analysis.ipynb
```

On peut aussi les ouvrir avec `jupyter notebook` et les exécuter un par un. Le
notebook 03 (recherche d'hyperparamètres) est le plus long.

## Résultats

Modèle retenu (sur la validation) : XGBoost, seuil de décision 0,32. Performances sur le test interne (33 007 clients) :

| Modèle | AUC ROC | AUC PR | Accuracy | Précision | Rappel | F1 |
|---|---|---|---|---|---|---|
| LightGBM | 0,890 | 0,731 | 0,856 | 0,655 | 0,675 | 0,665 |
| XGBoost (retenu) | 0,890 | 0,730 | 0,851 | 0,635 | 0,697 | 0,664 |
| Réseau de neurones | 0,887 | 0,724 | 0,853 | 0,644 | 0,680 | 0,662 |
| Random Forest | 0,887 | 0,723 | 0,854 | 0,652 | 0,668 | 0,660 |
| Extra Trees | 0,887 | 0,721 | 0,848 | 0,624 | 0,703 | 0,661 |
| Plus proches voisins | 0,876 | 0,703 | 0,835 | 0,594 | 0,701 | 0,643 |
| Régression logistique | 0,815 | 0,580 | 0,809 | 0,544 | 0,606 | 0,573 |
| Classe majoritaire | 0,500 | 0,212 | 0,788 | 0,000 | 0,000 | 0,000 |

Seuil propre à chaque modèle, choisi sur la validation. Les facteurs de départ les plus influents sont le nombre de produits, l'âge et l'inactivité.

## Démarche

1. Exploration : déséquilibre de la cible, profils partants et restants, corrélations.
2. Préparation : séparation stratifiée 60 / 20 / 20, pipeline `ColumnTransformer`
   (one-hot et standardisation) ajusté sur l'entraînement uniquement.
3. Modélisation : classe majoritaire et régression logistique (références), puis
   plus proches voisins, réseau de neurones, Random Forest, Extra Trees, XGBoost et
   LightGBM, réglés par validation croisée stratifiée.
4. Sélection du modèle et du seuil sur la validation, évaluation finale sur le test.
5. Analyse des erreurs, importance des variables, SHAP et analyse coût / seuil.

La graine aléatoire est fixée dans `src/config.py` (`RANDOM_STATE = 42`).
