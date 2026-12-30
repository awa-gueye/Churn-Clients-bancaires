"""Chargement des données et séparation train / validation / test."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

NOMS_JEUX = ("train", "validation", "test")


def charger_donnees_brutes(chemin=None):
    """Charge le fichier train.csv original, avec toutes ses colonnes."""
    chemin = chemin or config.DOSSIER_RAW / "train.csv"
    if not chemin.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin}. Voir le README.")
    return pd.read_csv(chemin)


def retirer_identifiants(donnees):
    """Supprime les colonnes non prédictives (identifiants et nom)."""
    return donnees.drop(columns=config.COLONNES_IDENTIFIANTS, errors="ignore")


def separer_donnees(donnees, part_validation=0.1, part_test=0.2):
    """Sépare les données en trois jeux stratifiés sur la cible.

    Retourne un dictionnaire {nom du jeu: (X, y)}.
    """
    X = donnees.drop(columns=config.CIBLE)
    y = donnees[config.CIBLE]

    # 1) On isole d'abord le jeu de test
    X_reste, X_test, y_reste, y_test = train_test_split(
        X, y, test_size=part_test, stratify=y, random_state=config.RANDOM_STATE
    )
    # 2) Puis la validation, avec une part recalculée sur le reste
    X_train, X_val, y_train, y_val = train_test_split(
        X_reste,
        y_reste,
        test_size=part_validation / (1 - part_test),
        stratify=y_reste,
        random_state=config.RANDOM_STATE,
    )
    return {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    }


def sauvegarder_jeux(jeux):
    """Écrit les trois jeux dans data/processed/ (avant toute transformation)."""
    config.DOSSIER_PROCESSED.mkdir(parents=True, exist_ok=True)
    for nom, (X, y) in jeux.items():
        X.assign(**{config.CIBLE: y}).to_csv(
            config.DOSSIER_PROCESSED / f"{nom}.csv", index=False
        )


def charger_jeux():
    """Relit les jeux créés par le notebook 02."""
    jeux = {}
    for nom in NOMS_JEUX:
        chemin = config.DOSSIER_PROCESSED / f"{nom}.csv"
        if not chemin.exists():
            raise FileNotFoundError(
                f"{chemin} absent : exécuter d'abord le notebook 02_preprocessing."
            )
        donnees = pd.read_csv(chemin)
        jeux[nom] = (donnees.drop(columns=config.CIBLE), donnees[config.CIBLE])
    return jeux
