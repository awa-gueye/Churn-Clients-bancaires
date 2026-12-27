"""Préparation des variables avec un ColumnTransformer scikit-learn.

Le transformateur est toujours placé dans un pipeline avec le modèle. Ainsi, il
est ajusté uniquement sur les données d'entraînement (y compris à l'intérieur de
chaque pli de la validation croisée), ce qui évite toute fuite d'information.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def construire_preprocesseur():
    """One-hot des catégorielles et standardisation des numériques."""
    preprocesseur = ColumnTransformer(
        transformers=[
            (
                "categorielles",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                config.VARIABLES_CATEGORIELLES,
            ),
            ("numeriques", StandardScaler(), config.VARIABLES_NUMERIQUES),
            ("binaires", "passthrough", config.VARIABLES_BINAIRES),
        ],
        verbose_feature_names_out=False,
    )
    # Sortie en DataFrame pour conserver le nom des variables
    return preprocesseur.set_output(transform="pandas")
