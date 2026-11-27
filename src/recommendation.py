"""Moteur de recommandation BookReco.

Entraînement (une seule fois, via train.py) :
    texte de chaque livre -> TF-IDF -> NearestNeighbors (similarité cosinus)
    -> sauvegarde dans models/book_recommender.pkl (joblib).

Utilisation (application) :
    chargement du modèle une seule fois, puis réponses immédiates.

Deux modes de recommandation :
- similaire : à partir d'un livre (ou de favoris), livres au contenu proche ;
- découverte : à partir d'un ou plusieurs genres, livres les plus appréciés.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from .data_preprocessing import slug
from .search import index_genres

RACINE = Path(__file__).resolve().parents[1]
MODELE_PATH = RACINE / "models" / "book_recommender.pkl"
NB_VOISINS = 40          # voisins précalculés par livre
VERSION_MODELE = 1

COLONNES_SORTIE = [
    "id", "titre", "auteur", "note", "nb_evaluations", "genres", "description",
    "couverture", "annee", "pages", "langue", "serie",
]


# ----------------------------------------------------------------------------
# Entraînement
# ----------------------------------------------------------------------------
def texte_du_livre(genres, cadre, personnages, auteur, description) -> str:
    """Regroupe les informations textuelles d'un livre en un seul texte.

    Les genres comptent double, l'auteur est un jeton unique, et la
    description apporte les thèmes et mots-clés.
    """
    jetons = [slug(g) for g in genres] * 2
    jetons += [slug(c) for c in cadre]
    jetons += [slug(p) for p in personnages]
    jetons.append("auteur_" + slug(auteur.split(",")[0]))
    jetons = [j for j in jetons if j and j != "auteur_"]
    return " ".join(jetons) + " " + description


def popularite(livres: pd.DataFrame) -> tuple[np.ndarray, float, float]:
    """Note moyenne pondérée (moyenne bayésienne).

    Un livre noté 4,8 par 5 personnes ne doit pas dépasser un livre noté 4,6
    par 500 000 personnes : la note est tirée vers la moyenne générale, avec
    d'autant plus de poids que le nombre d'évaluations est faible.
    """
    note = pd.Series(livres["note"].to_numpy(dtype=float, na_value=np.nan), index=livres.index)
    evaluations = livres["nb_evaluations"].astype(float)
    evalue = note.notna()
    moyenne_globale = float(note[evalue].mean())
    seuil = float(evaluations[evalue].median())
    poids = evaluations / (evaluations + seuil)
    score = poids * note + (1 - poids) * moyenne_globale
    score[~evalue] = np.nan
    return score.to_numpy(), moyenne_globale, seuil


def entrainer(livres: pd.DataFrame, nb_voisins: int = NB_VOISINS) -> dict:
    """Construit le modèle complet à partir du tableau propre des livres."""
    textes = [
        texte_du_livre(g, c, p, a, d)
        for g, c, p, a, d in zip(
            livres["genres"], livres["cadre"], livres["personnages"],
            livres["auteur"], livres["description"],
        )
    ]
    vectoriseur = TfidfVectorizer(
        stop_words="english",
        max_features=60_000,
        min_df=2,
        max_df=0.5,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrice = vectoriseur.fit_transform(textes)

    # Recherche des voisins : similarité cosinus = 1 - distance cosinus.
    nn = NearestNeighbors(n_neighbors=nb_voisins + 1, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(matrice)
    distances, indices = nn.kneighbors(matrice)

    n = matrice.shape[0]
    voisins = np.full((n, nb_voisins), -1, dtype=np.int32)
    similarites = np.zeros((n, nb_voisins), dtype=np.float32)
    for i in range(n):
        k = 0
        for j, d in zip(indices[i], distances[i]):
            if j == i:
                continue
            if k == nb_voisins:
                break
            voisins[i, k] = j
            similarites[i, k] = 1.0 - d
            k += 1
    similarites = np.nan_to_num(similarites, nan=0.0)

    score, moyenne_globale, seuil = popularite(livres)
    return {
        "version": VERSION_MODELE,
        "livres": livres.reset_index(drop=True),
        "vectoriseur": vectoriseur,
        "matrice": matrice,
        "nn": nn,
        "voisins": voisins,
        "similarites": similarites,
        "popularite": score,
        "moyenne_globale": moyenne_globale,
        "seuil_evaluations": seuil,
    }


def sauver_modele(modele: dict, chemin: Path = MODELE_PATH) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin, compress=3)


def charger_modele(chemin: Path = MODELE_PATH) -> dict:
    if not chemin.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {chemin}. Lancez « python train.py » une fois."
        )
    modele = joblib.load(chemin)
    if modele.get("version") != VERSION_MODELE:
        raise ValueError("Modèle obsolète : relancez « python train.py ».")
    return modele


# ----------------------------------------------------------------------------
# Utilisation
# ----------------------------------------------------------------------------
class Recommandeur:
    """Répond aux recherches de recommandations à partir du modèle entraîné."""

    def __init__(self, modele: dict):
        self.livres: pd.DataFrame = modele["livres"]
        self.matrice = modele["matrice"]
        self.nn: NearestNeighbors = modele["nn"]
        self.voisins: np.ndarray = modele["voisins"]
        self.similarites: np.ndarray = modele["similarites"]
        self.popularite: np.ndarray = modele["popularite"]
        self.moyenne_globale: float = modele["moyenne_globale"]
        self.seuil_evaluations: float = modele["seuil_evaluations"]

        self.ids = self.livres["id"].to_numpy()
        self.position = {id_: i for i, id_ in enumerate(self.ids)}
        # Clé de dédoublonnage : un même livre (titre + auteur) n'est proposé qu'une fois.
        self.cle = (self.livres["titre_norm"] + "|" + self.livres["auteur_norm"]).to_numpy()
        self.index_genre = index_genres(self.livres)
        self._pop = np.nan_to_num(self.popularite, nan=-1.0)

    @classmethod
    def depuis_fichier(cls, chemin: Path = MODELE_PATH) -> "Recommandeur":
        return cls(charger_modele(chemin))

    # --- Accès aux livres --------------------------------------------------
    def livre(self, id_) -> pd.Series | None:
        pos = self.position.get(str(id_))
        return None if pos is None else self.livres.iloc[pos]

    def existe(self, id_) -> bool:
        return str(id_) in self.position

    # --- Mode similaire ----------------------------------------------------
    def similaires(self, id_, n: int = 5) -> pd.DataFrame:
        """Les n livres au contenu le plus proche d'un livre donné."""
        pos = self.position.get(str(id_))
        if pos is None:
            return self._vide()
        candidats = [
            (int(j), float(s))
            for j, s in zip(self.voisins[pos], self.similarites[pos])
            if j >= 0
        ]
        choisis = self._selectionner({pos}, candidats, n)
        if len(choisis) < n:
            # Peu de voisins restent après dédoublonnage : on élargit la recherche.
            etendus = self._voisins_etendus(self.matrice[pos], 300)
            choisis = self._selectionner({pos}, etendus, n)
        return self._formater(choisis)

    def pour_favoris(self, ids, n: int = 8) -> pd.DataFrame:
        """Recommandations à partir de plusieurs livres (la liste des favoris)."""
        positions = sorted({self.position[str(i)] for i in ids if self.existe(i)})
        if not positions:
            return self._vide()
        moyenne = np.asarray(self.matrice[positions].mean(axis=0)).reshape(1, -1)
        vecteur = normalize(sp.csr_matrix(moyenne))
        candidats = self._voisins_etendus(vecteur, max(60, n * 10))
        choisis = self._selectionner(set(positions), candidats, n)
        return self._formater(choisis)

    # --- Mode découverte ---------------------------------------------------
    def decouverte(
        self,
        genres: list[str] | None = None,
        n: int = 8,
        graine: int | None = None,
    ) -> pd.DataFrame:
        """Livres les mieux notés d'un ou plusieurs genres.

        Avec une graine (graine=42 par exemple), la sélection est tirée au
        hasard parmi les 300 meilleurs : c'est le bouton « Surprenez-moi ».
        """
        pool = self._pool_genres(genres)
        pool = pool[np.argsort(-self._pop[pool], kind="stable")]
        if graine is not None:
            rng = np.random.default_rng(graine)
            pool = rng.permutation(pool[:300])
        # Pas de similarité en mode découverte : le score de tri est la popularité.
        candidats = [(int(j), 1.0) for j in pool]
        choisis = self._selectionner(set(), candidats, n)
        return self._formater(choisis, avec_similarite=False)

    # --- Outils internes ---------------------------------------------------
    def _pool_genres(self, genres: list[str] | None) -> np.ndarray:
        if not genres:
            return np.arange(len(self.livres))
        morceaux = [self.index_genre[g] for g in genres if g in self.index_genre]
        if not morceaux:
            return np.array([], dtype=np.int64)
        return np.unique(np.concatenate(morceaux))

    def _voisins_etendus(self, vecteur, n_requete: int) -> list[tuple[int, float]]:
        n_requete = min(n_requete, self.matrice.shape[0])
        distances, indices = self.nn.kneighbors(vecteur, n_neighbors=n_requete)
        return [
            (int(j), float(1.0 - d))
            for j, d in zip(indices[0], distances[0])
        ]

    def _selectionner(
        self,
        exclus: set[int],
        candidats: list[tuple[int, float]],
        n: int,
    ) -> list[tuple[int, float]]:
        """Garde n candidats : pas le livre lui-même, pas de doublon, pas de score nul."""
        vus = {self.cle[p] for p in exclus}
        ids_exclus = {self.ids[p] for p in exclus}
        choisis: list[tuple[int, float]] = []
        for j, s in candidats:
            if len(choisis) == n:
                break
            if j < 0 or j in exclus or s <= 0 or self.ids[j] in ids_exclus:
                continue
            if self.cle[j] in vus:
                continue
            vus.add(self.cle[j])
            choisis.append((j, s))
        return choisis

    def _formater(self, choisis: list[tuple[int, float]], avec_similarite: bool = True) -> pd.DataFrame:
        if not choisis:
            return self._vide()
        positions = [j for j, _ in choisis]
        resultat = self.livres.iloc[positions][COLONNES_SORTIE].copy()
        if avec_similarite:
            resultat["similarite"] = [round(s * 100) for _, s in choisis]
        resultat["popularite"] = self.popularite[positions]
        return resultat.reset_index(drop=True)

    def _vide(self) -> pd.DataFrame:
        return self.livres.iloc[0:0][COLONNES_SORTIE].assign(similarite=[], popularite=[])
