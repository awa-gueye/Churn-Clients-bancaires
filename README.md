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
  data/raw/          train.csv 
  data/processed/    jeux train / validation / test
  notebooks/         01_exploration, 02_preprocessing, 03_modeling, 04_error_analysis
  src/               config, data_loading, feature_engineering, preprocessing,
                     models, evaluation, visualisation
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

Modèle retenu (sur la validation) : XGBoost, seuil de décision 0,34.
Performances sur le test interne (33 007 clients, seuil optimisé par modèle) :

| Modèle | AUC ROC | AUC PR | Accuracy | Rappel | F1 |
|---|---|---|---|---|---|
| LightGBM | 0,890 | 0,730 | 0,852 | 0,684 | 0,662 |
| XGBoost (retenu) | 0,890 | 0,730 | 0,855 | 0,679 | 0,664 |
| Vote souple | 0,889 | 0,729 | 0,855 | 0,674 | 0,662 |
| Stacking | 0,890 | 0,729 | 0,852 | 0,688 | 0,663 |
| Random Forest | 0,888 | 0,726 | 0,850 | 0,697 | 0,662 |
| Réseau de neurones | 0,886 | 0,725 | 0,846 | 0,701 | 0,659 |
| Extra Trees | 0,887 | 0,722 | 0,846 | 0,698 | 0,658 |
| Plus proches voisins | 0,880 | 0,710 | 0,848 | 0,664 | 0,649 |
| Régression logistique | 0,871 | 0,694 | 0,843 | 0,673 | 0,644 |
| Classe majoritaire | 0,500 | 0,212 | 0,788 | 0,000 | 0,000 |

Les facteurs de départ les plus influents sont le nombre de produits, l'âge
et l'inactivité.

## Démarche

1. **Exploration** : déséquilibre de la cible, profils partants et restants,
   effets non linéaires (âge, nombre de produits), corrélations.
2. **Feature engineering** : création de 7 variables supplémentaires (interactions,
   indicatrices, discrétisation de l'âge) pour capturer les effets identifiés.
3. **Préparation** : séparation stratifiée 60 / 20 / 20, pipeline ColumnTransformer
   (one-hot et standardisation) ajusté sur l'entraînement uniquement.
4. **Modélisation** : 8 modèles individuels (classe majoritaire, régression
   logistique, KNN, MLP, Random Forest, Extra Trees, XGBoost, LightGBM),
   réglés par recherche aléatoire avec validation croisée stratifiée (8 à 20
   combinaisons par modèle). Modèles d'ensemble : stacking et vote souple
   sur les 4 meilleurs.
5. **Sélection** du modèle et du seuil sur la validation, évaluation finale sur
   le test.
6. **Analyse des erreurs** : profils des erreurs, importance par permutation,
   interprétabilité SHAP (globale et individuelle), analyse coût / seuil avec
   sensibilité aux hypothèses.

La graine aléatoire est fixée dans `src/config.py` (`RANDOM_STATE = 42`).

## Limites

Le jeu de données ne contient pas de dimension temporelle : on ne connaît ni la
date d'observation ni l'historique des interactions du client avec la banque.
Le modèle prédit donc un risque de départ à partir d'un instantané statique du
profil client, sans pouvoir exploiter d'éventuelles tendances (baisse d'activité,
retraits progressifs). En production, l'ajout de variables temporelles
(fréquence des transactions, évolution du solde) améliorerait la prédiction.
