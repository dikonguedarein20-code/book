"""Recherche, suggestions et filtres par genre.

Toutes les fonctions reçoivent le tableau des livres (DataFrame) et renvoient
des résultats ; elles ne dépendent pas de Streamlit et sont testables seules.
"""

from __future__ import annotations

import difflib
from collections import Counter

import numpy as np
import pandas as pd

from .data_preprocessing import normaliser

# Étiquettes du dataset qui décrivent un format ou un public, pas un genre.
ETIQUETTES_NON_GENRE = {"Audiobook", "Kindle", "Nook", "Ebook", "Novels", "Adult"}

TRI_OPTIONS = {
    "Pertinence": "pertinence",
    "Mieux notés": "note",
    "Plus évalués": "evaluations",
    "Titre (A → Z)": "titre",
    "Plus récents": "annee",
}


def index_genres(livres: pd.DataFrame) -> dict[str, np.ndarray]:
    """Associe à chaque genre les positions (ligne) des livres qui le portent."""
    index: dict[str, list[int]] = {}
    for position, genres in enumerate(livres["genres"]):
        for genre in genres:
            index.setdefault(genre, []).append(position)
    return {g: np.array(p, dtype=np.int64) for g, p in index.items()}


def genres_populaires(livres: pd.DataFrame, n: int = 40) -> list[tuple[str, int]]:
    """Genres les plus représentés dans le dataset, avec leur nombre de livres."""
    compte = Counter(g for genres in livres["genres"] for g in genres)
    classes = [
        (genre, nb)
        for genre, nb in compte.most_common()
        if genre not in ETIQUETTES_NON_GENRE
    ]
    return classes[:n]


def rechercher(
    livres: pd.DataFrame,
    requete: str = "",
    genre: str | None = None,
    index_genre: dict[str, np.ndarray] | None = None,
    tri: str = "pertinence",
) -> pd.DataFrame:
    """Recherche par titre ou auteur, filtrée par genre et triée.

    La recherche ignore la casse et les accents (« hermès » trouve « Hermes »).
    """
    resultats = livres
    if genre and genre != "Tous" and index_genre is not None:
        positions = index_genre.get(genre, np.array([], dtype=np.int64))
        resultats = livres.iloc[positions]

    requete_norm = normaliser(requete)
    if requete_norm:
        masque = (
            resultats["titre_norm"].str.contains(requete_norm, regex=False)
            | resultats["auteur_norm"].str.contains(requete_norm, regex=False)
        )
        resultats = resultats[masque].copy()
        # Pertinence : titre qui commence par la requête, puis titre qui la contient,
        # puis auteur ; à égalité, les livres les plus évalués d'abord.
        rang = np.where(
            resultats["titre_norm"].str.startswith(requete_norm), 0,
            np.where(resultats["titre_norm"].str.contains(requete_norm, regex=False), 1, 2),
        )
        resultats["_rang"] = rang
        resultats = resultats.sort_values(["_rang", "nb_evaluations"], ascending=[True, False])
        resultats = resultats.drop(columns="_rang")
    else:
        resultats = resultats.copy()

    return _trier(resultats, tri, avec_pertinence=bool(requete_norm))


def _trier(df: pd.DataFrame, tri: str, avec_pertinence: bool) -> pd.DataFrame:
    if tri == "note":
        return df.sort_values(["note", "nb_evaluations"], ascending=[False, False], na_position="last")
    if tri == "evaluations":
        return df.sort_values("nb_evaluations", ascending=False)
    if tri == "titre":
        return df.sort_values("titre_norm")
    if tri == "annee":
        return df.sort_values("annee", ascending=False, na_position="last")
    if avec_pertinence:
        return df  # déjà trié par pertinence dans rechercher()
    return df.sort_values("nb_evaluations", ascending=False)


def suggestions(
    livres: pd.DataFrame,
    requete: str,
    n: int = 6,
    titres_uniques: list[str] | None = None,
) -> pd.DataFrame:
    """Propositions pendant la saisie.

    1. titres et auteurs qui commencent par la saisie ;
    2. sinon, titres proches (faute de frappe) grâce à difflib.
    """
    requete_norm = normaliser(requete)
    if len(requete_norm) < 2:
        return livres.iloc[0:0]

    debut = livres[livres["titre_norm"].str.startswith(requete_norm)]
    auteurs = livres[livres["auteur_norm"].str.startswith(requete_norm)]
    trouves = pd.concat([debut, auteurs]).drop_duplicates(subset="id")
    trouves = trouves.sort_values("nb_evaluations", ascending=False).head(n)

    if len(trouves) < n and titres_uniques:
        proches = difflib.get_close_matches(requete_norm, titres_uniques, n=n, cutoff=0.75)
        if proches:
            supplement = livres[livres["titre_norm"].isin(proches)]
            supplement = supplement.sort_values("nb_evaluations", ascending=False)
            trouves = pd.concat([trouves, supplement]).drop_duplicates(subset="id").head(n)
    return trouves


def titres_uniques(livres: pd.DataFrame) -> list[str]:
    """Liste des titres normalisés, calculée une seule fois pour difflib."""
    return sorted(set(livres["titre_norm"]))
