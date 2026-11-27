"""Mise en forme HTML des livres (couvertures, notes, résumés).

Toutes les valeurs venant des données sont échappées avant d'être insérées
dans le HTML, et les valeurs manquantes sont remplacées par un libellé
explicite plutôt que par une valeur inventée.
"""

from __future__ import annotations

import base64
import html
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
COUVERTURE_ABSENTE = RACINE / "assets" / "images" / "couverture_absente.svg"
LOGO = RACINE / "assets" / "logo.svg"


def est_vide(valeur) -> bool:
    if valeur is None:
        return True
    if isinstance(valeur, float) and math.isnan(valeur):
        return True
    try:
        return bool(pd.isna(valeur))
    except (TypeError, ValueError):
        return False


def echapper(valeur) -> str:
    return "" if est_vide(valeur) else html.escape(str(valeur))


def compacte(markup: str) -> str:
    """Supprime l'indentation et les retours à la ligne d'un bloc HTML.

    Markdown lit une ligne indentée de 4 espaces comme du code : sans cette
    étape, le HTML des cartes et des fiches s'afficherait en texte brut.
    """
    return " ".join(ligne.strip() for ligne in markup.splitlines() if ligne.strip())


@lru_cache(maxsize=1)
def _image_absente() -> str:
    donnees = base64.b64encode(COUVERTURE_ABSENTE.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{donnees}"


@lru_cache(maxsize=1)
def logo_html() -> str:
    return LOGO.read_text(encoding="utf-8")


def url_couverture(couverture) -> str:
    """Adresse de la couverture, ou image de remplacement si elle manque."""
    if isinstance(couverture, str) and couverture.startswith(("http://", "https://")):
        return couverture
    return _image_absente()


def note_texte(note) -> str:
    if est_vide(note):
        return "Non noté"
    return f"{float(note):.2f}".replace(".", ",") + " / 5"


def nombre_texte(n) -> str:
    """1234567 -> « 1 234 567 » (séparateur français)."""
    if est_vide(n):
        return "0"
    return f"{int(n):,}".replace(",", " ")


def pages_texte(pages) -> str:
    return "Non renseigné" if est_vide(pages) else f"{int(pages)} pages"


def annee_texte(annee) -> str:
    return "Non renseignée" if est_vide(annee) else str(int(annee))


def resume(description, longueur: int = 170) -> str:
    """Court résumé coupé à la fin d'un mot."""
    if est_vide(description) or not str(description).strip():
        return "Pas de description disponible pour ce livre."
    texte = " ".join(str(description).split())
    if len(texte) <= longueur:
        return texte
    coupe = texte[:longueur].rsplit(" ", 1)[0]
    return coupe.rstrip(" ,;:.") + "…"


def couverture_html(livre, grande: bool = False) -> str:
    """Balise image de la couverture d'un livre."""
    classe = "cover cover-grande" if grande else "cover"
    src = url_couverture(livre.get("couverture"))
    alt = echapper(livre.get("titre", "Couverture"))
    return (
        f'<div class="{classe}"><img src="{src}" alt="{alt}" loading="lazy" '
        f'referrerpolicy="no-referrer"/></div>'
    )


def genres_html(genres, maximum: int = 3) -> str:
    if not isinstance(genres, list) or not genres:
        return ""
    return "".join(f'<span class="badge">{echapper(g)}</span>' for g in genres[:maximum])


def carte_html(livre, mention: str | None = None) -> str:
    """Carte d'un livre : couverture, titre, auteur, note, genre, indicateur."""
    titre = echapper(livre.get("titre"))
    auteur = echapper(livre.get("auteur"))
    genre = (livre.get("genres") or ["Genre non renseigné"])[0]
    pied = f'<div class="mention">{echapper(mention)}</div>' if mention else ""
    return f"""
    <div class="carte">
        {couverture_html(livre)}
        <div class="carte-corps">
            <div class="carte-titre" title="{titre}">{titre}</div>
            <div class="carte-auteur">{auteur}</div>
            <div class="carte-meta">
                <span class="etoile">★</span> {note_texte(livre.get("note"))}
                <span class="genre-court">{echapper(genre)}</span>
            </div>
            {pied}
        </div>
    </div>
    """
