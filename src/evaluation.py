"""Métriques, courbes, matrices de confusion et analyse coût / seuil."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config
from src.visualisation import sauvegarder_figure

SEUILS = np.linspace(0.01, 0.99, 99)


def probabilites(modele, X):
    """Probabilité estimée de départ."""
    return modele.predict_proba(X)[:, 1]


def calculer_metriques(y, proba, seuil=0.5):
    """Métriques sur la classe partante pour un seuil de décision donné."""
    prediction = (proba >= seuil).astype(int)
    return {
        "AUC ROC": roc_auc_score(y, proba),
        "AUC PR": average_precision_score(y, proba),
        "accuracy": accuracy_score(y, prediction),
        "précision": precision_score(y, prediction, zero_division=0),
        "rappel": recall_score(y, prediction),
        "F1": f1_score(y, prediction),
        "seuil": seuil,
    }


def meilleur_seuil_f1(y, proba):
    """Seuil qui maximise le F1 (à calculer sur la validation, jamais sur le test)."""
    scores = [f1_score(y, proba >= seuil) for seuil in SEUILS]
    return float(SEUILS[int(np.argmax(scores))])


def tableau_comparatif(modeles, X, y, seuils=None):
    """Tableau des métriques de tous les modèles, trié par AUC PR.

    seuils : dictionnaire {nom: seuil}. Par défaut, 0,5 pour tous.
    """
    lignes = {
        nom: calculer_metriques(
            y, probabilites(modele, X), 0.5 if seuils is None else seuils[nom]
        )
        for nom, modele in modeles.items()
    }
    return pd.DataFrame(lignes).T.sort_values("AUC PR", ascending=False)


def tracer_courbes(modeles, X, y, nom_fichier):
    """Courbes ROC et précision-rappel de quelques modèles (quatre au maximum)."""
    fig, (axe_roc, axe_pr) = plt.subplots(1, 2, figsize=(12, 4.8))
    for (nom, modele), couleur in zip(modeles.items(), config.COULEURS_COURBES):
        proba = probabilites(modele, X)
        fpr, tpr, _ = roc_curve(y, proba)
        precision, rappel, _ = precision_recall_curve(y, proba)
        axe_roc.plot(
            fpr, tpr, color=couleur, lw=2,
            label=f"{nom} ({roc_auc_score(y, proba):.3f})",
        )
        axe_pr.plot(
            rappel, precision, color=couleur, lw=2,
            label=f"{nom} ({average_precision_score(y, proba):.3f})",
        )
    # Références d'un classement au hasard
    axe_roc.plot([0, 1], [0, 1], "--", color=config.GRIS, lw=1, label="Hasard (0.500)")
    axe_pr.axhline(
        np.mean(y), ls="--", color=config.GRIS, lw=1, label=f"Hasard ({np.mean(y):.3f})"
    )
    axe_roc.set(title="Courbe ROC", xlabel="Taux de faux positifs", ylabel="Rappel")
    axe_pr.set(title="Courbe précision-rappel", xlabel="Rappel", ylabel="Précision")
    axe_roc.legend(loc="lower right", fontsize=9)
    axe_pr.legend(loc="lower left", fontsize=9)
    sauvegarder_figure(fig, nom_fichier)
    return fig


def tracer_matrices_confusion(cas, y, nom_fichier):
    """Matrices de confusion côte à côte.

    cas : dictionnaire {titre: prédictions binaires}.
    """
    fig, axes = plt.subplots(1, len(cas), figsize=(4.6 * len(cas), 4), squeeze=False)
    etiquettes = ["Reste", "Part"]
    for axe, (titre, prediction) in zip(axes[0], cas.items()):
        matrice = confusion_matrix(y, prediction)
        # Couleur selon la part de chaque classe réelle, effectifs en annotation
        proportions = matrice / matrice.sum(axis=1, keepdims=True)
        annotations = np.array(
            [
                [f"{n}\n{p:.0%}" for n, p in zip(ligne_n, ligne_p)]
                for ligne_n, ligne_p in zip(matrice, proportions)
            ]
        )
        sns.heatmap(
            proportions, annot=annotations, fmt="", cmap="Blues", vmin=0, vmax=1,
            cbar=False, xticklabels=etiquettes, yticklabels=etiquettes,
            linewidths=2, ax=axe,
        )
        axe.set(title=titre, xlabel="Classe prédite", ylabel="Classe réelle")
    sauvegarder_figure(fig, nom_fichier)
    return fig


# Analyse coût / seuil

def cout_par_client(y, proba, seuil, cout_perte, cout_action, taux_succes):
    """Coût moyen par client si l'on contacte ceux dont le score dépasse le seuil.

    cout_perte  : valeur perdue quand un client part
    cout_action : coût d'une action de rétention
    taux_succes : probabilité que l'action retienne un client qui allait partir
    """
    y = np.asarray(y)
    cible = proba >= seuil
    cout = np.where(cible, cout_action, 0.0)
    cout += y * cout_perte * np.where(cible, 1 - taux_succes, 1.0)
    return float(cout.mean())


def seuil_theorique(cout_perte, cout_action, taux_succes):
    """Seuil optimal pour des probabilités bien calibrées.

    Contacter un client est rentable si p * taux_succes * cout_perte > cout_action.
    """
    return cout_action / (taux_succes * cout_perte)


def courbe_des_couts(y, proba, **couts):
    """Coût moyen par client pour chaque seuil."""
    return pd.Series(
        [cout_par_client(y, proba, seuil, **couts) for seuil in SEUILS], index=SEUILS
    )
