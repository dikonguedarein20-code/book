"""Nettoyage du dataset brut (books_original.csv) vers un tableau propre.

Étapes :
1. chargement et sélection des colonnes utiles ;
2. suppression des livres sans titre et des doublons (même identifiant,
   ou même titre et même auteur : on garde l'édition la plus évaluée) ;
3. conversion des types (notes, nombres de pages, années) ;
4. traitement des valeurs manquantes (aucune note, description ou couverture
   n'est inventée : on utilise un libellé « non renseigné » ou une image de
   remplacement, jamais une valeur fabriquée) ;
5. transformation des listes stockées en texte (genres, cadre, personnages).
"""

from __future__ import annotations

import ast
import re
import unicodedata
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DONNEES_BRUTES = RACINE / "data" / "books_original.csv"
DONNEES_PROPRES = RACINE / "data" / "books_clean.csv"

def normaliser(texte) -> str:
    """Minuscules, sans accents, espaces réduits : sert à la recherche."""
    if not isinstance(texte, str):
        return ""
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", texte.lower()).strip()


def vers_liste(valeur) -> list[str]:
    """Convertit le texte d'une colonne liste en liste Python.

    ast.literal_eval n'exécute que des littéraux : c'est sans risque pour
    des données lues depuis un fichier.
    """
    if isinstance(valeur, list):
        return valeur
    if not isinstance(valeur, str) or not valeur.strip():
        return []
    try:
        resultat = ast.literal_eval(valeur)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(resultat, (list, tuple)):
        return []
    return [str(x).strip() for x in resultat if str(x).strip()]


def slug(texte: str) -> str:
    """« Science Fiction » -> « science_fiction » (un seul jeton pour le TF-IDF)."""
    return re.sub(r"[^a-z0-9]+", "_", normaliser(texte)).strip("_")


def charger_brut(chemin: Path = DONNEES_BRUTES) -> pd.DataFrame:
    return pd.read_csv(chemin, low_memory=False)


def nettoyer(brut: pd.DataFrame) -> pd.DataFrame:
    """Transforme le dataset brut en tableau propre (une ligne par livre)."""
    df = brut.copy()
    df.columns = [c.strip() for c in df.columns]

    # --- Titres et auteurs -------------------------------------------------
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df = df[df["title"] != ""]
    df["author"] = df["author"].fillna("Auteur inconnu").astype(str).str.strip()

    # --- Doublons -----------------------------------------------------------
    df = df.drop_duplicates(subset="bookId", keep="first")
    df["note"] = pd.to_numeric(df["rating"], errors="coerce")
    df["nb_evaluations"] = pd.to_numeric(df["numRatings"], errors="coerce").fillna(0).astype(int)
    df = df.sort_values("nb_evaluations", ascending=False)
    cle = df["title"].map(normaliser) + "|" + df["author"].map(normaliser)
    df = df[~cle.duplicated(keep="first")]

    # --- Valeurs manquantes et types ---------------------------------------
    # Une note de 0 signifie « aucune évaluation » : on ne l'affiche pas comme 0.
    df.loc[df["note"] <= 0, "note"] = pd.NA
    df["note"] = df["note"].astype("Float64")
    df["description"] = (
        df["description"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df["pages"] = pd.to_numeric(df["pages"], errors="coerce").astype("Int64")
    df["pourcent_aime"] = pd.to_numeric(df["likedPercent"], errors="coerce").astype("Float64")
    df["couverture"] = df["coverImg"].fillna("").astype(str).str.strip()
    df["langue"] = df["language"].fillna("Non renseignée")
    df["editeur"] = df["publisher"].fillna("Non renseigné")
    df["format"] = df["bookFormat"].fillna("Non renseigné")
    df["serie"] = df["series"].fillna("").astype(str).str.strip()

    # Année : date de publication, sinon première publication.
    date = pd.to_datetime(df["publishDate"], errors="coerce", format="mixed")
    premiere = pd.to_datetime(df["firstPublishDate"], errors="coerce", format="mixed")
    df["annee"] = date.dt.year.fillna(premiere.dt.year).astype("Int64")

    # --- Listes -------------------------------------------------------------
    for col, nom in [("genres", "genres"), ("setting", "cadre"), ("characters", "personnages")]:
        df[nom] = df[col].map(vers_liste)
    df["personnages"] = df["personnages"].map(lambda l: l[:10])

    # --- Identifiants de recherche -----------------------------------------
    df["titre_norm"] = df["title"].map(normaliser)
    df["auteur_norm"] = df["author"].map(normaliser)

    colonnes = {
        "bookId": "id",
        "title": "titre",
        "author": "auteur",
        "description": "description",
        "note": "note",
        "nb_evaluations": "nb_evaluations",
        "pages": "pages",
        "annee": "annee",
        "langue": "langue",
        "editeur": "editeur",
        "format": "format",
        "serie": "serie",
        "pourcent_aime": "pourcent_aime",
        "couverture": "couverture",
        "genres": "genres",
        "cadre": "cadre",
        "personnages": "personnages",
        "titre_norm": "titre_norm",
        "auteur_norm": "auteur_norm",
    }
    propre = df[list(colonnes)].rename(columns=colonnes).reset_index(drop=True)
    propre["id"] = propre["id"].astype(str)
    return propre


def sauver(propre: pd.DataFrame, chemin: Path = DONNEES_PROPRES) -> None:
    """Écrit le tableau propre en CSV (les listes sont sauvegardées en texte)."""
    export = propre.copy()
    for col in ["genres", "cadre", "personnages"]:
        export[col] = export[col].map(repr)
    export.to_csv(chemin, index=False, encoding="utf-8")


def charger_propre(chemin: Path = DONNEES_PROPRES) -> pd.DataFrame:
    """Relit le CSV propre (les listes sont reconverties)."""
    df = pd.read_csv(chemin, dtype={"id": str}, low_memory=False)
    for col in ["genres", "cadre", "personnages"]:
        df[col] = df[col].map(vers_liste)
    return df


if __name__ == "__main__":
    propre = nettoyer(charger_brut())
    sauver(propre)
    print(f"{len(propre)} livres propres écrits dans {DONNEES_PROPRES}")
