"""Préparation des variables avec un ColumnTransformer scikit-learn.

Le transformateur est toujours placé dans un pipeline avec le modèle. Ainsi, il
est ajusté uniquement sur les données d'entraînement (y compris à l'intérieur de
chaque pli de la validation croisée), ce qui évite toute fuite d'information.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


# Variables numériques étendues : les variables d'origine plus celles construites
# par le feature engineering qui nécessitent une standardisation
NUMERIQUES_ETENDUES = config.VARIABLES_NUMERIQUES + [
    "Age_x_NumOfProducts",
    "Balance_par_Salaire",
    "Score_x_Age",
]

# Variables binaires étendues : les variables d'origine plus les indicatrices
# construites (déjà en 0/1, pas besoin de standardisation)
BINAIRES_ETENDUES = config.VARIABLES_BINAIRES + [
    "Solde_nul",
    "Produits_3_ou_plus",
    "Ancien_inactif",
]

# Tranche d'âge : variable ordinale (0 à 3), traitée comme numérique
ORDINALES = ["Tranche_age"]


def construire_preprocesseur():
    """One-hot des catégorielles, standardisation des numériques et passage
    direct des binaires et ordinales."""
    preprocesseur = ColumnTransformer(
        transformers=[
            (
                "categorielles",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                config.VARIABLES_CATEGORIELLES,
            ),
            ("numeriques", StandardScaler(), NUMERIQUES_ETENDUES),
            ("binaires", "passthrough", BINAIRES_ETENDUES),
            ("ordinales", "passthrough", ORDINALES),
        ],
        verbose_feature_names_out=False,
    )
    return preprocesseur.set_output(transform="pandas")
