"""Style des graphiques et figures d'exploration."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src import config


def appliquer_style():
    """Style commun à toutes les figures."""
    sns.set_theme(
        style="whitegrid",
        rc={
            "grid.color": "#e6e6e3",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.dpi": 100,
        },
    )


def sauvegarder_figure(fig, nom):
    """Enregistre une figure dans reports/figures/."""
    config.DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.DOSSIER_FIGURES / f"{nom}.png", dpi=150, bbox_inches="tight")


def tracer_cible(y):
    """Effectif et proportion de chaque classe."""
    effectifs = y.value_counts().sort_index()
    fig, axe = plt.subplots(figsize=(5.5, 4))
    barres = axe.bar(
        ["Reste (0)", "Part (1)"], effectifs,
        color=[config.COULEUR_RESTANT, config.COULEUR_PARTANT], width=0.6,
    )
    axe.bar_label(barres, labels=[f"{n}\n{n / len(y):.1%}" for n in effectifs])
    axe.set(title="Distribution de la cible", ylabel="Nombre de clients")
    axe.set_ylim(0, effectifs.max() * 1.18)
    sauvegarder_figure(fig, "01_distribution_cible")
    return fig


def tracer_distributions_numeriques(donnees, variables):
    """Densité de chaque variable numérique, partants contre restants."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for axe, variable in zip(axes.flat, variables):
        discrete = donnees[variable].nunique() <= 15
        bords = (
            np.arange(donnees[variable].min() - 0.5, donnees[variable].max() + 1)
            if discrete
            else np.histogram_bin_edges(donnees[variable], bins=35)
        )
        for classe, nom, couleur in [
            (0, "Reste", config.COULEUR_RESTANT),
            (1, "Part", config.COULEUR_PARTANT),
        ]:
            axe.hist(
                donnees.loc[donnees[config.CIBLE] == classe, variable], bins=bords,
                density=True, histtype="step", lw=2, color=couleur, label=nom,
            )
        axe.set_title(variable)
        axe.set_ylabel("Densité")
    axes.flat[0].legend()
    sauvegarder_figure(fig, "01_distributions_numeriques")
    return fig


def tracer_taux_churn(donnees, variables):
    """Taux de départ par modalité, avec le taux moyen en référence."""
    taux_moyen = donnees[config.CIBLE].mean()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for axe, variable in zip(axes.flat, variables):
        taux = donnees.groupby(variable)[config.CIBLE].mean()
        etiquettes = [
            str(int(v)) if isinstance(v, float) else str(v) for v in taux.index
        ]
        barres = axe.bar(etiquettes, taux, color=config.COULEUR_RESTANT, width=0.6)
        axe.bar_label(barres, labels=[f"{t:.0%}" for t in taux], fontsize=9)
        axe.axhline(taux_moyen, ls="--", lw=1, color=config.GRIS)
        axe.set(title=variable, ylabel="Taux de départ", ylim=(0, 1))
    for axe in axes.flat[len(variables):]:
        axe.remove()
    fig.suptitle(f"Taux de départ par modalité (tirets : moyenne {taux_moyen:.1%})")
    sauvegarder_figure(fig, "01_taux_churn_par_modalite")
    return fig


def tracer_churn_par_age(donnees):
    """Taux de départ selon l'âge (âges comptant au moins 100 clients)."""
    groupes = donnees.groupby(donnees["Age"].round())[config.CIBLE].agg(["mean", "size"])
    groupes = groupes[groupes["size"] >= 100]
    fig, axe = plt.subplots(figsize=(9, 4))
    axe.plot(groupes.index, groupes["mean"], color=config.COULEUR_RESTANT, lw=2)
    axe.axhline(donnees[config.CIBLE].mean(), ls="--", lw=1, color=config.GRIS)
    axe.set(title="Taux de départ selon l'âge", xlabel="Âge", ylabel="Taux de départ")
    sauvegarder_figure(fig, "01_churn_par_age")
    return fig


def tracer_correlations(donnees):
    """Matrice des corrélations linéaires entre variables numériques et cible."""
    correlations = donnees.select_dtypes("number").corr()
    masque = np.triu(np.ones_like(correlations, dtype=bool), k=1)
    fig, axe = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        correlations, mask=masque, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, linewidths=2, ax=axe,
    )
    axe.set_title("Corrélations de Pearson")
    sauvegarder_figure(fig, "01_correlations")
    return fig
