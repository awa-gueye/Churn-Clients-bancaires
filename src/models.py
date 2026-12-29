"""Définition des modèles, des grilles d'hyperparamètres et de leur réglage.

Ce module centralise la construction des pipelines (préparation + modèle),
les espaces de recherche d'hyperparamètres et les fonctions de réglage par
validation croisée. Les grilles sont suffisamment larges pour permettre à la
recherche aléatoire de couvrir des zones variées de l'espace.
"""

import time

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src import config
from src.preprocessing import construire_preprocesseur

GRAINE = config.RANDOM_STATE


def construire_pipeline(modele, smote=False):
    """Assemble préparation, SMOTE éventuel et modèle.

    Avec le pipeline d'imbalanced-learn, SMOTE n'agit que pendant l'ajustement :
    les jeux de validation et de test ne sont jamais rééchantillonnés.
    """
    etapes = [("preparation", construire_preprocesseur())]
    if smote:
        etapes.append(("smote", SMOTE(random_state=GRAINE)))
    etapes.append(("modele", modele))
    return Pipeline(etapes)


def validation_croisee(n_plis=5):
    """Plis stratifiés, identiques pour tous les modèles."""
    return StratifiedKFold(n_splits=n_plis, shuffle=True, random_state=GRAINE)


def catalogue_modeles():
    """Retourne {nom: (modèle, espace de recherche, nombre de tirages)}.

    Les grilles ont été élargies par rapport à la version initiale pour mieux
    explorer l'espace des hyperparamètres. Le nombre de tirages est augmenté
    en proportion.
    """
    return {
        "Classe majoritaire": (DummyClassifier(strategy="most_frequent"), {}, 1),
        "Regression logistique": (
            LogisticRegression(max_iter=2000, random_state=GRAINE),
            {
                "C": [0.001, 0.01, 0.1, 1, 10],
                "class_weight": [None, "balanced"],
            },
            10,
        ),
        "Plus proches voisins": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [21, 51, 101, 151],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"],
            },
            10,
        ),
        "Reseau de neurones": (
            MLPClassifier(early_stopping=True, max_iter=400, random_state=GRAINE),
            {
                "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
                "alpha": [1e-4, 1e-3, 1e-2],
                "learning_rate_init": [0.001, 0.01],
                "batch_size": [256, 512],
            },
            12,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=GRAINE),
            {
                "n_estimators": [200, 300],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 4, 5],
                "min_samples_leaf": [10, 20, 50],
                "subsample": [0.8, 1.0],
            },
            12,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=GRAINE, n_jobs=1),
            {
                "n_estimators": [200, 400, 600],
                "max_depth": [8, 12, 16, None],
                "min_samples_leaf": [2, 5, 10, 20],
                "max_features": ["sqrt", 0.3, 0.5],
                "class_weight": [None, "balanced"],
            },
            20,
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=GRAINE, n_jobs=1),
            {
                "n_estimators": [200, 400, 600],
                "max_depth": [10, 14, 18, None],
                "min_samples_leaf": [2, 5, 10],
                "max_features": [0.3, 0.5, 0.8],
                "class_weight": [None, "balanced"],
            },
            20,
        ),
        "XGBoost": (
            XGBClassifier(
                tree_method="hist", eval_metric="logloss",
                random_state=GRAINE, n_jobs=1,
            ),
            {
                "n_estimators": [200, 400, 600, 800],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 4, 6],
                "min_child_weight": [1, 5, 10],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_alpha": [0, 0.1, 1],
                "reg_lambda": [1, 5],
                "scale_pos_weight": [1, 3.7],
            },
            30,
        ),
        "LightGBM": (
            LGBMClassifier(random_state=GRAINE, n_jobs=1, verbose=-1),
            {
                "n_estimators": [200, 400, 600, 800],
                "learning_rate": [0.01, 0.05, 0.1],
                "num_leaves": [15, 31, 63],
                "min_child_samples": [10, 20, 50],
                "subsample": [0.7, 0.8, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_alpha": [0, 0.1, 1],
                "reg_lambda": [0, 1, 5],
                "class_weight": [None, "balanced"],
            },
            30,
        ),
    }


def regler_modele(nom, X, y):
    """Recherche aléatoire d'hyperparamètres par validation croisée stratifiée.

    La métrique optimisée est l'AUC précision-rappel (average precision), plus
    informative que l'accuracy quand la classe d'intérêt est minoritaire.
    Retourne le pipeline réajusté sur tout l'entraînement et un résumé.
    """
    modele, espace, n_tirages = catalogue_modeles()[nom]
    recherche = RandomizedSearchCV(
        construire_pipeline(modele),
        {f"modele__{cle}": valeurs for cle, valeurs in espace.items()},
        n_iter=n_tirages,
        scoring="average_precision",
        cv=validation_croisee(),
        random_state=GRAINE,
        n_jobs=-1,
    )
    debut = time.perf_counter()
    recherche.fit(X, y)
    meilleur = recherche.best_index_
    resume = {
        "modele": nom,
        "AUC PR (CV)": recherche.best_score_,
        "ecart-type (CV)": recherche.cv_results_["std_test_score"][meilleur],
        "duree (s)": round(time.perf_counter() - debut),
        "hyperparametres": {
            cle.replace("modele__", ""): valeur
            for cle, valeur in recherche.best_params_.items()
        },
    }
    return recherche.best_estimator_, resume


def construire_stacking(modeles_base, X, y):
    """Construit un méta-modèle par stacking des meilleurs estimateurs.

    Les modèles de base fournissent leurs probabilités de classe positive au
    méta-classifieur (régression logistique), qui apprend la combinaison
    optimale par validation croisée.
    """
    estimateurs = []
    for nom, pipeline in modeles_base.items():
        estimateurs.append((nom, pipeline))

    stacking = StackingClassifier(
        estimators=estimateurs,
        final_estimator=LogisticRegression(max_iter=1000, random_state=GRAINE),
        cv=validation_croisee(),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=-1,
    )
    debut = time.perf_counter()
    stacking.fit(X, y)
    duree = round(time.perf_counter() - debut)
    return stacking, duree


def construire_voting(modeles_base, X, y):
    """Construit un classifieur par vote souple (soft voting).

    Chaque modèle de base contribue avec ses probabilités estimées. La
    prédiction finale est la moyenne des probabilités.
    """
    estimateurs = [(nom, pipeline) for nom, pipeline in modeles_base.items()]
    voting = VotingClassifier(
        estimators=estimateurs,
        voting="soft",
        n_jobs=-1,
    )
    debut = time.perf_counter()
    voting.fit(X, y)
    duree = round(time.perf_counter() - debut)
    return voting, duree


def sauvegarder(objet, nom):
    """Enregistre un objet dans models/."""
    config.DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(objet, config.DOSSIER_MODELES / f"{nom}.joblib", compress=3)


def charger(nom):
    """Relit un objet enregistré par le notebook 03."""
    return joblib.load(config.DOSSIER_MODELES / f"{nom}.joblib")
