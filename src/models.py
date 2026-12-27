"""Définition des modèles, des grilles d'hyperparamètres et de leur réglage."""

import time

import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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

    Les modèles utilisent un seul processeur : le parallélisme est géré par la
    recherche d'hyperparamètres.
    """
    return {
        "Classe majoritaire": (DummyClassifier(strategy="most_frequent"), {}, 1),
        "Régression logistique": (
            LogisticRegression(max_iter=2000, random_state=GRAINE),
            {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
            8,
        ),
        "Plus proches voisins": (
            KNeighborsClassifier(),
            {"n_neighbors": [25, 51, 101, 201], "weights": ["uniform", "distance"]},
            8,
        ),
        "Réseau de neurones": (
            MLPClassifier(early_stopping=True, max_iter=200, random_state=GRAINE),
            {
                "hidden_layer_sizes": [(32,), (64,), (64, 32)],
                "alpha": [1e-4, 1e-3, 1e-2],
                "batch_size": [256, 512],
            },
            8,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=GRAINE, n_jobs=1),
            {
                "n_estimators": [200, 300],
                "max_depth": [8, 12, 16],
                "min_samples_leaf": [5, 20, 50],
                "max_features": ["sqrt", 0.5],
                "class_weight": [None, "balanced"],
            },
            10,
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=GRAINE, n_jobs=1),
            {
                "n_estimators": [200, 300],
                "max_depth": [10, 14, 18],
                "min_samples_leaf": [5, 10, 30],
                "max_features": [0.5, 0.8, None],
                "class_weight": [None, "balanced"],
            },
            10,
        ),
        "XGBoost": (
            XGBClassifier(
                tree_method="hist", eval_metric="logloss", random_state=GRAINE, n_jobs=1
            ),
            {
                "n_estimators": [200, 400, 600],
                "learning_rate": [0.02, 0.05, 0.1],
                "max_depth": [3, 4, 6],
                "min_child_weight": [1, 5, 20],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.7, 1.0],
                "scale_pos_weight": [1, 3.7],
            },
            20,
        ),
        "LightGBM": (
            LGBMClassifier(random_state=GRAINE, n_jobs=1, verbose=-1),
            {
                "n_estimators": [200, 400, 600],
                "learning_rate": [0.02, 0.05, 0.1],
                "num_leaves": [15, 31, 63],
                "min_child_samples": [20, 50, 100],
                "subsample": [0.8, 1.0],
                "subsample_freq": [1],
                "colsample_bytree": [0.7, 1.0],
                "class_weight": [None, "balanced"],
            },
            20,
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
        "modèle": nom,
        "AUC PR (CV)": recherche.best_score_,
        "écart-type (CV)": recherche.cv_results_["std_test_score"][meilleur],
        "durée (s)": round(time.perf_counter() - debut),
        "hyperparamètres": {
            cle.replace("modele__", ""): valeur
            for cle, valeur in recherche.best_params_.items()
        },
    }
    return recherche.best_estimator_, resume


def sauvegarder(objet, nom):
    """Enregistre un objet dans models/."""
    config.DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(objet, config.DOSSIER_MODELES / f"{nom}.joblib", compress=3)


def charger(nom):
    """Relit un objet enregistré par le notebook 03."""
    return joblib.load(config.DOSSIER_MODELES / f"{nom}.joblib")
