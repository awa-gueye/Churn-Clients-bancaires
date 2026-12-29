"""Paramètres partagés : graine aléatoire, chemins, noms de colonnes, couleurs."""


from pathlib import Path

RANDOM_STATE = 42

# Chemins, définis à partir de la racine du dépôt
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_PROCESSED = RACINE / "data" / "processed"
DOSSIER_FIGURES = RACINE / "reports" / "figures"
DOSSIER_MODELES = RACINE / "models"

# Colonnes
CIBLE = "Exited"
COLONNES_IDENTIFIANTS = ["id", "CustomerId", "Surname"]
VARIABLES_CATEGORIELLES = ["Geography", "Gender"]
VARIABLES_NUMERIQUES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]
# Variables déjà codées en 0/1 : elles sont transmises sans transformation
VARIABLES_BINAIRES = ["HasCrCard", "IsActiveMember"]

# Variables construites (feature engineering)
VARIABLES_CONSTRUITES = [
    "Age_x_NumOfProducts",
    "Balance_par_Salaire",
    "Solde_nul",
    "Produits_3_ou_plus",
    "Tranche_age",
    "Score_x_Age",
    "Ancien_inactif",
]

# Couleurs des graphiques (palette lisible par les daltoniens)
COULEUR_RESTANT = "#2a78d6"
COULEUR_PARTANT = "#eb6834"
COULEURS_COURBES = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
GRIS = "#8a8a85"
