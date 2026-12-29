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

## Étapes clés

1. **Exploration** : analyse du déséquilibre de la cible (21 % de churn), des
   profils partants et restants, et des effets non linéaires (âge, nombre de
   produits).
2. **Feature engineering** : création de 7 variables supplémentaires
   (interactions, indicatrices, discrétisation de l'âge).
3. **Préparation** : séparation stratifiée 60 / 20 / 20, pipeline
   ColumnTransformer (one-hot et standardisation) ajusté sur l'entraînement
   uniquement.
4. **Modélisation** : 8 modèles individuels (classe majoritaire, régression
   logistique, KNN, MLP, Random Forest, Extra Trees, XGBoost, LightGBM),
   réglés par recherche aléatoire avec validation croisée stratifiée. Modèles
   d'ensemble : stacking et vote souple sur les 4 meilleurs.
5. **Sélection** du modèle et du seuil de décision sur la validation,
   évaluation finale sur le test interne.
6. **Analyse des erreurs** : profils des erreurs, importance par permutation,
   interprétabilité SHAP (globale et individuelle), analyse coût / seuil avec
   hypothèses explicites et analyse de sensibilité.

La graine aléatoire est fixée dans `src/config.py` (`RANDOM_STATE = 42`).

## Technologies utilisées

| Catégorie | Bibliothèques |
|---|---|
| Manipulation de données | pandas, numpy |
| Apprentissage statistique | scikit-learn, imbalanced-learn |
| Gradient boosting | XGBoost, LightGBM |
| Interprétabilité | SHAP |
| Visualisation | matplotlib, seaborn |
| Notebooks | Jupyter |
| Langage | Python 3.12 |

Les versions exactes sont fixées dans `requirements.txt`.

## Organisation du dépôt

```
bank-churn/
  data/raw/          train.csv (non versionné)
  data/processed/    jeux train / validation / test (générés)
  notebooks/         01_exploration, 02_preprocessing, 03_modeling, 04_error_analysis
  src/               config, data_loading, feature_engineering, preprocessing,
                     models, evaluation, visualisation
  reports/figures/   graphiques et tableaux produits par les notebooks
  models/            modèles entraînés (générés, non versionnés)
```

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

## Limites

Le jeu de données ne contient pas de dimension temporelle : on ne connaît ni la
date d'observation ni l'historique des interactions du client avec la banque.
Le modèle prédit donc un risque de départ à partir d'un instantané statique du
profil client, sans pouvoir exploiter d'éventuelles tendances (baisse d'activité,
retraits progressifs). En production, l'ajout de variables temporelles
(fréquence des transactions, évolution du solde) améliorerait la prédiction.
