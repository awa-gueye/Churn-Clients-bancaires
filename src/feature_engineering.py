"""Construction de variables supplémentaires à partir des données brutes.

Ces variables capturent des interactions et des effets non linéaires que les
modèles linéaires ne peuvent pas apprendre seuls, et elles aident aussi les
modèles à base d'arbres en rendant explicites des combinaisons informatives.
"""

import numpy as np
import pandas as pd


def construire_variables(donnees):
    """Ajoute les variables construites au DataFrame.

    Toutes les transformations sont déterministes et ne dépendent que de la
    ligne elle-même : elles peuvent être appliquées avant ou après la
    séparation sans risque de fuite d'information.
    """
    df = donnees.copy()

    # Interaction âge et nombre de produits : les clients âgés avec plusieurs
    # produits ont un profil de départ très différent
    df["Age_x_NumOfProducts"] = df["Age"] * df["NumOfProducts"]

    # Ratio solde / salaire : mesure de l'engagement financier relatif du client
    df["Balance_par_Salaire"] = df["Balance"] / df["EstimatedSalary"].replace(0, np.nan)
    df["Balance_par_Salaire"] = df["Balance_par_Salaire"].fillna(0)

    # Indicatrice de solde nul : un tiers des clients ont un solde nul, ce qui
    # correspond à un profil particulier (compte secondaire ou dormant)
    df["Solde_nul"] = (df["Balance"] == 0).astype(int)

    # Indicatrice de 3 produits ou plus : le taux de churn est très élevé pour
    # ces clients (le graphique d'exploration le montre clairement)
    df["Produits_3_ou_plus"] = (df["NumOfProducts"] >= 3).astype(int)

    # Tranche d'âge : discrétisation de l'âge en quatre groupes pour capturer
    # l'effet non linéaire observé en exploration (pic entre 40 et 60 ans)
    df["Tranche_age"] = pd.cut(
        df["Age"],
        bins=[0, 30, 40, 50, 100],
        labels=[0, 1, 2, 3],
    ).astype(int)

    # Interaction score de crédit et âge
    df["Score_x_Age"] = df["CreditScore"] * df["Age"]

    # Client ancien mais inactif : ancienneté supérieure à la médiane (5 ans)
    # et non actif, un profil à risque
    df["Ancien_inactif"] = ((df["Tenure"] >= 5) & (df["IsActiveMember"] == 0)).astype(int)

    return df
