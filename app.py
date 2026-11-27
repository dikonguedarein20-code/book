"""BookReco — application web de recommandation de livres (Streamlit).

Lancement :  python -m streamlit run app.py
Préparation (une fois) :  python train.py
"""

from __future__ import annotations

import math
import random

import pandas as pd
import plotly.express as px
import streamlit as st

from src.affichage import (
    annee_texte,
    carte_html,
    compacte,
    couverture_html,
    echapper,
    est_vide,
    genres_html,
    logo_html,
    nombre_texte,
    note_texte,
    pages_texte,
    resume,
)
from src.recommendation import MODELE_PATH, Recommandeur
from src.search import TRI_OPTIONS, genres_populaires, rechercher, suggestions, titres_uniques

st.set_page_config(page_title="BookReco", page_icon="📚", layout="wide", initial_sidebar_state="collapsed")

PAGES = ["Accueil", "Recherche", "Découverte", "Populaires", "Favoris", "Historique", "Tableau de bord"]
PAR_PAGE = 24
NB_GENRES = 80


# ============================================================================
# Chargement (une seule fois par processus)
# ============================================================================
@st.cache_resource(show_spinner="Chargement de BookReco…")
def charger_moteur() -> Recommandeur:
    return Recommandeur.depuis_fichier()


@st.cache_resource
def charger_titres(_moteur: Recommandeur) -> list[str]:
    return titres_uniques(_moteur.livres)


@st.cache_resource
def charger_genres(_moteur: Recommandeur) -> list[tuple[str, int]]:
    return genres_populaires(_moteur.livres, NB_GENRES)


if not MODELE_PATH.exists():
    st.error(
        "Le modèle n'est pas encore préparé. Lancez une fois la commande "
        "`python train.py` dans le dossier du projet, puis rechargez la page."
    )
    st.stop()

try:
    moteur = charger_moteur()
except (FileNotFoundError, ValueError) as erreur:
    st.error(str(erreur))
    st.stop()

TITRES = charger_titres(moteur)
GENRES_TOP = charger_genres(moteur)
NOMS_GENRES = [g for g, _ in GENRES_TOP]


# ============================================================================
# État de session
# ============================================================================
VALEURS_PAR_DEFAUT = {
    "vue": "Accueil",
    "nav": "Accueil",
    "livre_id": None,
    "favoris": [],
    "historique": [],
    "recherche": "",
    "genre_filtre": "Tous",
    "tri": "Pertinence",
    "page_num": 0,
    "prefs": [],
    "genres_decouverte": [],
    "graine": None,
    "genre_pop": "Tous",
    "sombre": False,
}
for cle, valeur in VALEURS_PAR_DEFAUT.items():
    st.session_state.setdefault(cle, valeur)


# ============================================================================
# Actions (callbacks)
# ============================================================================
def aller(vue: str) -> None:
    st.session_state["vue"] = vue
    st.session_state["nav"] = vue if vue in PAGES else None


def _changement_nav() -> None:
    choix = st.session_state.get("nav")
    if choix:
        st.session_state["vue"] = choix
    else:
        # Clic sur l'onglet déjà actif : on le garde sélectionné.
        st.session_state["nav"] = st.session_state["vue"] if st.session_state["vue"] in PAGES else None


def ouvrir_livre(id_) -> None:
    id_ = str(id_)
    st.session_state["livre_id"] = id_
    st.session_state["vue"] = "Fiche"
    st.session_state["nav"] = None
    historique = [h for h in st.session_state["historique"] if h != id_]
    st.session_state["historique"] = ([id_] + historique)[:30]


def basculer_favori(id_) -> None:
    id_ = str(id_)
    favoris = st.session_state["favoris"]
    if id_ in favoris:
        favoris.remove(id_)
    else:
        favoris.append(id_)


def rechercher_depuis_accueil() -> None:
    st.session_state["recherche"] = st.session_state.get("q_accueil", "")
    st.session_state["page_num"] = 0
    aller("Recherche")


def parcourir_genre(genre: str) -> None:
    st.session_state["genre_filtre"] = genre if genre in NOMS_GENRES else "Tous"
    st.session_state["recherche"] = ""
    st.session_state["page_num"] = 0
    aller("Recherche")


def remettre_page_zero() -> None:
    st.session_state["page_num"] = 0


def changer_page(delta: int) -> None:
    st.session_state["page_num"] = max(0, st.session_state["page_num"] + delta)


def surprendre() -> None:
    st.session_state["graine"] = random.randint(1, 10_000_000)


def vider_historique() -> None:
    st.session_state["historique"] = []


# ============================================================================
# Composants
# ============================================================================
def grille(
    df: pd.DataFrame,
    colonnes: int = 4,
    cle: str = "g",
    mention: str = "similarite",
    retirer: bool = False,
) -> None:
    """Affiche des cartes de livres en grille, avec bouton « Voir la fiche »."""
    if df.empty:
        return
    cols = st.columns(colonnes)
    for i, (_, livre) in enumerate(df.iterrows()):
        libelle = None
        if mention == "similarite" and "similarite" in livre and not est_vide(livre["similarite"]):
            libelle = f"Similarité {int(livre['similarite'])} %"
        elif mention == "popularite" and "popularite" in livre and not est_vide(livre["popularite"]):
            libelle = f"Score pondéré {float(livre['popularite']):.2f}".replace(".", ",")
        with cols[i % colonnes]:
            st.markdown(compacte(carte_html(livre, libelle)), unsafe_allow_html=True)
            st.button(
                "Voir la fiche",
                key=f"{cle}-voir-{i}-{livre['id']}",
                on_click=ouvrir_livre,
                args=(livre["id"],),
                width="stretch",
            )
            if retirer:
                st.button(
                    "Retirer des favoris",
                    key=f"{cle}-retirer-{i}-{livre['id']}",
                    on_click=basculer_favori,
                    args=(livre["id"],),
                    width="stretch",
                )
            st.write("")


def titre_section(texte: str) -> None:
    st.markdown(f'<div class="titre-section">{echapper(texte)}</div>', unsafe_allow_html=True)


def message_vide(texte: str) -> None:
    st.markdown(f'<div class="vide">{echapper(texte)}</div>', unsafe_allow_html=True)


def livres_par_ids(ids: list[str]) -> pd.DataFrame:
    positions = [moteur.position[i] for i in ids if i in moteur.position]
    return moteur.livres.iloc[positions]


# ============================================================================
# Barre latérale : préférences et apparence
# ============================================================================
with st.sidebar:
    st.markdown("### Vos préférences")
    st.multiselect(
        "Genres préférés",
        options=NOMS_GENRES,
        key="prefs",
        help="Influence les suggestions de l'accueil et de la page Découverte.",
    )
    st.toggle("Mode sombre", key="sombre")
    st.caption(f"{nombre_texte(len(moteur.livres))} livres dans la base.")


# ============================================================================
# Apparence
# ============================================================================
def css(sombre: bool) -> str:
    if sombre:
        fond, carte, texte, discret, bord, vert = "#0B1628", "#13233F", "#F1EADB", "#A9B4C7", "#24395E", "#7FD1A8"
    else:
        fond, carte, texte, discret, bord, vert = "#F8F3E6", "#FFFFFF", "#0F1F3D", "#5B6474", "#E9E1CC", "#1F4D3A"
    return f"""
<style>
:root {{
    --nuit: #0F1F3D; --or: #C9A227; --creme: #F8F3E6;
    --carte: {carte}; --texte: {texte}; --discret: {discret}; --bord: {bord}; --vert: {vert};
}}
.stApp {{ background: {fond}; color: {texte}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stStatusWidget"] {{ display: none !important; }}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {texte}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}

@keyframes monte {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
.hero, .carte, .fiche, .titre-section {{ animation: monte .5s ease both; }}

.entete {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-bottom: 1rem; }}
.entete svg {{ height: 56px; width: auto; }}
.entete .sous {{ color: var(--discret); font-size: .95rem; }}

.hero {{
    background: linear-gradient(125deg, #0F1F3D 0%, #15365a 55%, #1F4D3A 100%);
    border-radius: 24px; padding: 2.4rem 2.6rem; margin-bottom: 1.4rem;
    box-shadow: 0 18px 40px rgba(15,31,61,.25); position: relative; overflow: hidden;
}}
.hero::after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
    border-radius: 50%; background: radial-gradient(circle, rgba(201,162,39,.35), transparent 70%); }}
.hero h1 {{ font-family: Georgia, 'Times New Roman', serif; color: #F8F3E6 !important; font-size: 2.5rem; margin: 0 0 .5rem; letter-spacing: -.5px; }}
.hero p {{ color: #E9D98A !important; font-size: 1.05rem; margin: 0; max-width: 620px; }}

.titre-section {{
    font-family: Georgia, 'Times New Roman', serif; font-size: 1.55rem; color: var(--texte);
    border-left: 4px solid var(--or); padding-left: .7rem; margin: 2rem 0 1rem;
}}
.vide {{ background: var(--carte); border: 1px dashed var(--or); border-radius: 14px; padding: 1.2rem; color: var(--texte); }}

.cover {{ aspect-ratio: 2 / 3; border-radius: 12px; overflow: hidden; box-shadow: 0 10px 22px rgba(15,31,61,.18); background: #15365a; }}
.cover img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.cover-grande {{ max-width: 340px; margin: 0 auto; }}

.carte {{
    background: var(--carte); border: 1px solid var(--bord); border-radius: 16px; overflow: hidden;
    box-shadow: 0 8px 22px rgba(15,31,61,.08); transition: transform .2s ease, box-shadow .2s ease; margin-bottom: .5rem;
}}
.carte:hover {{ transform: translateY(-4px); box-shadow: 0 16px 34px rgba(15,31,61,.16); }}
.carte .cover {{ border-radius: 0; box-shadow: none; }}
.carte-corps {{ padding: .75rem .9rem .9rem; }}
.carte-titre {{ font-family: Georgia, serif; font-weight: 700; color: var(--texte); line-height: 1.25;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; min-height: 2.5em; }}
.carte-auteur {{ color: var(--discret); font-size: .85rem; margin: .2rem 0 .5rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.carte-meta {{ font-size: .85rem; display: flex; gap: .45rem; align-items: center; flex-wrap: wrap; color: var(--texte); }}
.etoile {{ color: var(--or); }}
.genre-court {{ background: rgba(127,209,168,.16); color: var(--vert); padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: .75rem; }}
.mention {{ margin-top: .45rem; color: var(--vert); font-weight: 700; font-size: .85rem; }}
.badge {{ display: inline-block; background: rgba(201,162,39,.2); color: var(--texte); padding: .25rem .75rem;
    border-radius: 999px; font-size: .8rem; font-weight: 600; margin: 0 .35rem .35rem 0; }}

.fiche h1 {{ font-family: Georgia, serif; font-size: 2.2rem; line-height: 1.15; margin: 0 0 .3rem; color: var(--texte) !important; }}
.fiche .auteur {{ font-size: 1.15rem; color: var(--discret); margin-bottom: .8rem; }}
.desc {{ line-height: 1.75; font-size: 1.02rem; color: var(--texte); margin-top: 1rem; }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .7rem; margin: 1rem 0; }}
.stat {{ background: var(--carte); border: 1px solid var(--bord); border-radius: 14px; padding: .75rem 1rem; }}
.stat b {{ display: block; font-size: 1.05rem; color: var(--texte); }}
.stat span {{ color: var(--discret); font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; }}

.stButton > button {{ border-radius: 999px; font-weight: 600; background: var(--carte); color: var(--texte); border: 1px solid var(--bord); }}
.stButton > button:hover {{ border-color: var(--or); color: var(--texte); }}
.stButton > button:disabled {{ opacity: .45; }}
.stButton > button[kind="primary"] {{ background: var(--or); color: var(--nuit); border: none; }}
.stButton > button[kind="primary"]:hover {{ background: #E7C25A; color: var(--nuit); }}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="select"] > div > div, [data-baseweb="textarea"] {{ background: var(--carte) !important; }}
[data-baseweb="input"] input, [data-baseweb="select"] span, [data-baseweb="select"] input {{ color: var(--texte) !important; }}
[role="radiogroup"] button {{ background: var(--carte) !important; color: var(--texte) !important; border-color: var(--bord) !important; }}
[role="radiogroup"] button[aria-checked="true"] {{ background: var(--or) !important; color: var(--nuit) !important; font-weight: 700; }}
.entete svg text {{ fill: var(--texte) !important; }}
[data-testid="stSidebar"] {{ background: {carte}; }}

@media (max-width: 640px) {{
    .hero {{ padding: 1.4rem 1.3rem; }}
    .hero h1 {{ font-size: 1.8rem; }}
    .fiche h1 {{ font-size: 1.6rem; }}
    .titre-section {{ font-size: 1.3rem; }}
}}
</style>
"""


# ============================================================================
# En-tête et navigation
# ============================================================================
st.markdown(compacte(css(st.session_state["sombre"])), unsafe_allow_html=True)

st.markdown(
    compacte(
        f'<div class="entete">{logo_html()}'
        f'<div class="sous">{nombre_texte(len(moteur.livres))} livres · genres, avis et recommandations</div></div>'
    ),
    unsafe_allow_html=True,
)

st.segmented_control(
    "Navigation",
    options=PAGES,
    key="nav",
    on_change=_changement_nav,
    label_visibility="collapsed",
)

vue = st.session_state["vue"]


# ============================================================================
# Pages
# ============================================================================
def page_accueil() -> None:
    st.markdown(
        compacte(
            """
            <div class="hero">
                <h1>Trouvez votre prochaine lecture</h1>
                <p>Recherchez un livre ou un auteur, explorez les genres, ou laissez BookReco
                vous proposer des livres qui vous ressemblent.</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([5, 2])
    with c1:
        st.text_input(
            "Recherche",
            key="q_accueil",
            placeholder="Titre ou auteur : The Hunger Games, Jane Austen, Tolkien…",
            label_visibility="collapsed",
            on_change=rechercher_depuis_accueil,
        )
    with c2:
        st.button("Découvrir les livres", type="primary", width="stretch", on_click=rechercher_depuis_accueil)

    titre_section("Livres populaires")
    grille(moteur.decouverte(None, n=6), colonnes=6, cle="pop-accueil", mention="popularite")

    titre_section("Explorer par genre")
    colonnes = st.columns(6)
    for i, (genre, nombre) in enumerate(GENRES_TOP[:12]):
        with colonnes[i % 6]:
            st.button(
                f"{genre}",
                key=f"genre-accueil-{i}",
                on_click=parcourir_genre,
                args=(genre,),
                width="stretch",
                help=f"{nombre} livres",
            )

    if st.session_state["favoris"]:
        titre_section("Pour vous, d'après vos favoris")
        grille(moteur.pour_favoris(st.session_state["favoris"], n=5), colonnes=5, cle="reco-accueil")
    else:
        titre_section("Découverte selon vos préférences")
        prefs = st.session_state["prefs"] or None
        grille(moteur.decouverte(prefs, n=5), colonnes=5, cle="decouv-accueil", mention="popularite")
        if not prefs:
            st.caption("Choisissez vos genres préférés dans la barre latérale pour personnaliser cette sélection.")


def page_recherche() -> None:
    titre_section("Rechercher un livre")
    c1, c2, c3 = st.columns([4, 2, 2])
    with c1:
        requete = st.text_input(
            "Titre ou auteur",
            key="recherche",
            placeholder="Titre ou auteur (les fautes de frappe sont acceptées)",
            label_visibility="collapsed",
            on_change=remettre_page_zero,
        )
    with c2:
        genre = st.selectbox("Genre", ["Tous"] + NOMS_GENRES, key="genre_filtre", on_change=remettre_page_zero)
    with c3:
        tri = st.selectbox("Trier par", list(TRI_OPTIONS), key="tri", on_change=remettre_page_zero)

    if requete.strip():
        propositions = suggestions(moteur.livres, requete, n=6, titres_uniques=TITRES)
        if not propositions.empty:
            st.caption("Suggestions")
            cols = st.columns(len(propositions))
            for i, (_, livre) in enumerate(propositions.iterrows()):
                with cols[i]:
                    st.button(
                        f"{livre['titre'][:38]}",
                        key=f"sugg-{i}-{livre['id']}",
                        on_click=ouvrir_livre,
                        args=(livre["id"],),
                        width="stretch",
                        help=livre["auteur"],
                    )

    resultats = rechercher(
        moteur.livres,
        requete,
        genre,
        index_genre=moteur.index_genre,
        tri=TRI_OPTIONS[tri],
    )

    if resultats.empty:
        message_vide(
            "Aucun livre ne correspond à votre recherche. Vérifiez l'orthographe, "
            "essayez le nom de l'auteur, ou choisissez « Tous » dans les genres."
        )
        return

    total = len(resultats)
    pages = max(1, math.ceil(total / PAR_PAGE))
    page = min(st.session_state["page_num"], pages - 1)
    debut = page * PAR_PAGE
    st.caption(f"{nombre_texte(total)} livre(s) trouvé(s) · page {page + 1} sur {pages}")
    grille(resultats.iloc[debut:debut + PAR_PAGE], colonnes=4, cle="rech", mention="aucune")

    if pages > 1:
        p1, p2, p3 = st.columns([1, 2, 1])
        with p1:
            st.button("← Précédent", key="prev", disabled=page == 0, on_click=changer_page, args=(-1,), width="stretch")
        with p3:
            st.button("Suivant →", key="next", disabled=page >= pages - 1, on_click=changer_page, args=(1,), width="stretch")


def page_decouverte() -> None:
    titre_section("Mode découverte")
    st.caption("Choisissez un ou plusieurs genres : BookReco vous propose les livres les mieux appréciés de ces genres.")
    c1, c2 = st.columns([4, 1])
    with c1:
        genres = st.multiselect("Genres", options=NOMS_GENRES, key="genres_decouverte", placeholder="Tous les genres")
    with c2:
        st.write("")
        st.button("Surprenez-moi", type="primary", width="stretch", on_click=surprendre)

    graine = st.session_state["graine"]
    livres = moteur.decouverte(genres or None, n=12, graine=graine)
    if livres.empty:
        message_vide("Aucun livre pour cette sélection.")
    else:
        grille(livres, colonnes=4, cle="decouv", mention="popularite")


def page_populaires() -> None:
    titre_section("Livres populaires")
    st.caption(
        "Classés par note pondérée : une note élevée comptée sur un grand nombre d'avis "
        "compte davantage qu'une note élevée sur peu d'avis."
    )
    genre = st.selectbox("Genre", ["Tous"] + NOMS_GENRES, key="genre_pop")
    livres = moteur.decouverte(None if genre == "Tous" else [genre], n=PAR_PAGE)
    grille(livres, colonnes=4, cle="pop", mention="popularite")


def page_favoris() -> None:
    titre_section("Mes favoris")
    favoris = st.session_state["favoris"]
    if not favoris:
        message_vide("Vous n'avez pas encore de favoris. Ouvrez une fiche de livre et cliquez sur « Ajouter aux favoris ».")
        return
    grille(livres_par_ids(favoris), colonnes=5, cle="fav", mention="aucune", retirer=True)

    titre_section("Recommandations pour vous")
    st.caption("Calculées à partir de l'ensemble de vos favoris.")
    grille(moteur.pour_favoris(favoris, n=8), colonnes=4, cle="reco-fav")


def page_historique() -> None:
    titre_section("Historique de consultation")
    historique = st.session_state["historique"]
    if not historique:
        message_vide("Aucun livre consulté pour le moment.")
        return
    c1, c2 = st.columns([4, 1])
    with c1:
        st.caption(f"{len(historique)} livre(s), du plus récent au plus ancien")
    with c2:
        st.button("Effacer l'historique", key="vider", on_click=vider_historique, width="stretch")
    grille(livres_par_ids(historique), colonnes=5, cle="hist", mention="aucune")


@st.cache_data(show_spinner=False)
def statistiques(_livres: pd.DataFrame) -> dict:
    notes = _livres["note"].dropna().astype(float)
    return {
        "livres": len(_livres),
        "auteurs": _livres["auteur"].nunique(),
        "notes": notes,
        "note_moyenne": float(notes.mean()) if len(notes) else float("nan"),
        "avec_note": len(notes),
        "annees": _livres["annee"].dropna().astype(int),
        "langues": _livres["langue"].value_counts().head(8),
        "auteurs_top": _livres["auteur"].value_counts().head(10),
    }


def page_tableau_de_bord() -> None:
    titre_section("Tableau de bord")
    stats = statistiques(moteur.livres)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Livres", nombre_texte(stats["livres"]))
    k2.metric("Auteurs", nombre_texte(stats["auteurs"]))
    k3.metric("Note moyenne", f"{stats['note_moyenne']:.2f}".replace(".", ",") if stats["avec_note"] else "—")
    k4.metric("Livres notés", f"{stats['avec_note'] / stats['livres'] * 100:.0f} %".replace(".", ","))

    couleurs = ["#0F1F3D", "#C9A227", "#1F4D3A", "#3B6E8F", "#8C5A2B", "#6B4E9B"]
    c1, c2 = st.columns(2)
    with c1:
        genres_df = pd.DataFrame(GENRES_TOP[:15], columns=["genre", "livres"])
        fig = px.bar(genres_df.iloc[::-1], x="livres", y="genre", orientation="h",
                     title="Genres les plus représentés", color_discrete_sequence=[couleurs[0]])
        fig.update_layout(height=460, margin=dict(l=10, r=10, t=50, b=10), yaxis_title=None, xaxis_title="Nombre de livres")
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.histogram(stats["notes"], nbins=40, title="Répartition des notes moyennes",
                           color_discrete_sequence=[couleurs[1]])
        fig.update_layout(height=460, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Note moyenne",
                          yaxis_title="Nombre de livres", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        annees = stats["annees"]
        annees = annees[(annees >= 1900) & (annees <= 2026)]
        fig = px.histogram(annees, nbins=60, title="Livres par année de publication",
                           color_discrete_sequence=[couleurs[2]])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Année",
                          yaxis_title="Nombre de livres", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c4:
        langues = stats["langues"].rename_axis("langue").reset_index(name="livres")
        fig = px.bar(langues.iloc[::-1], x="livres", y="langue", orientation="h",
                     title="Langues", color_discrete_sequence=[couleurs[3]])
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), yaxis_title=None, xaxis_title="Nombre de livres")
        st.plotly_chart(fig, width="stretch")

    titre_section("Auteurs les plus présents")
    auteurs = stats["auteurs_top"].rename_axis("auteur").reset_index(name="livres")
    st.dataframe(auteurs, hide_index=True, width="stretch")


def page_fiche() -> None:
    id_ = st.session_state["livre_id"]
    livre = moteur.livre(id_) if id_ else None
    if livre is None:
        message_vide("Ce livre est introuvable dans la base.")
        st.button("Retour à l'accueil", on_click=aller, args=("Accueil",))
        return

    favori = str(livre["id"]) in st.session_state["favoris"]
    c_couv, c_info = st.columns([1, 2.3], gap="large")

    with c_couv:
        st.markdown(compacte(couverture_html(livre, grande=True)), unsafe_allow_html=True)
        st.write("")
        st.button(
            "💔 Retirer des favoris" if favori else "❤️ Ajouter aux favoris",
            type="secondary" if favori else "primary",
            width="stretch",
            key="btn_favori",
            on_click=basculer_favori,
            args=(livre["id"],),
        )

    with c_info:
        serie = f'<div class="auteur">{echapper(livre["serie"])}</div>' if livre["serie"] else ""
        fiche_html = (
            f'<div class="fiche">'
            f'<h1>{echapper(livre["titre"])}</h1>'
            f'<div class="auteur">{echapper(livre["auteur"])}</div>'
            f"{serie}"
            f'{genres_html(livre["genres"], maximum=6)}'
            f'<div class="stats">'
            f'<div class="stat"><b>★ {note_texte(livre["note"])}</b><span>Note moyenne</span></div>'
            f'<div class="stat"><b>{nombre_texte(livre["nb_evaluations"])}</b><span>Évaluations</span></div>'
            f'<div class="stat"><b>{pages_texte(livre["pages"])}</b><span>Pages</span></div>'
            f'<div class="stat"><b>{annee_texte(livre["annee"])}</b><span>Publication</span></div>'
            f'<div class="stat"><b>{echapper(livre["langue"])}</b><span>Langue</span></div>'
            f'<div class="stat"><b>{echapper(livre["format"])}</b><span>Format</span></div>'
            f"</div>"
            f'<div class="desc">{echapper(livre["description"]) or "Pas de description disponible pour ce livre."}</div>'
            f"</div>"
        )
        st.markdown(fiche_html, unsafe_allow_html=True)

    titre_section("Livres similaires")
    similaires = moteur.similaires(livre["id"], n=5)
    if similaires.empty:
        message_vide(
            "Ce livre n'a pas assez d'informations pour proposer des livres similaires. "
            "Essayez le mode découverte."
        )
    else:
        grille(similaires, colonnes=5, cle="sim", mention="similarite")
        st.caption(
            "La similarité mesure la proximité du contenu (genres, cadre, personnages, auteur et description)."
        )

    if livre["genres"]:
        titre_section(f"Dans le genre « {livre['genres'][0]} »")
        meme_genre = moteur.decouverte([livre["genres"][0]], n=6)
        meme_genre = meme_genre[meme_genre["id"] != livre["id"]].head(5)
        grille(meme_genre, colonnes=5, cle="genre-fiche", mention="popularite")


# ============================================================================
# Aiguillage
# ============================================================================
PAGES_RENDUES = {
    "Accueil": page_accueil,
    "Recherche": page_recherche,
    "Découverte": page_decouverte,
    "Populaires": page_populaires,
    "Favoris": page_favoris,
    "Historique": page_historique,
    "Tableau de bord": page_tableau_de_bord,
    "Fiche": page_fiche,
}
PAGES_RENDUES.get(vue, page_accueil)()
