"""Tests de BookReco.

Lancement :  python -m unittest discover -s tests -v

Les tests de recherche et de recommandation utilisent le modèle entraîné
(models/book_recommender.pkl) : lancez « python train.py » avant.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.affichage import note_texte, resume, url_couverture  # noqa: E402
from src.data_preprocessing import normaliser, nettoyer, vers_liste  # noqa: E402
from src.recommendation import MODELE_PATH, Recommandeur  # noqa: E402
from src.search import rechercher, suggestions, titres_uniques  # noqa: E402


@unittest.skipUnless(MODELE_PATH.exists(), "Modèle absent : lancez python train.py")
class TestsAvecModele(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.moteur = Recommandeur.depuis_fichier()
        cls.livres = cls.moteur.livres
        cls.index = cls.moteur.index_genre
        cls.titres = titres_uniques(cls.livres)
        cls.hunger = cls.livres[cls.livres["titre"] == "The Hunger Games"].iloc[0]["id"]

    # --- Recherche ----------------------------------------------------------
    def test_titre_existant_est_trouve(self):
        resultats = rechercher(self.livres, "hunger games")
        self.assertIn(self.hunger, resultats["id"].tolist())

    def test_titre_inexistant_donne_resultat_vide(self):
        self.assertTrue(rechercher(self.livres, "zzqxqzzq-introuvable").empty)

    def test_recherche_par_auteur(self):
        resultats = rechercher(self.livres, "tolkien")
        self.assertGreater(len(resultats), 0)
        self.assertTrue(resultats["auteur"].str.contains("Tolkien").any())

    def test_recherche_sans_accents(self):
        avec = rechercher(self.livres, "Étranger")
        sans = rechercher(self.livres, "etranger")
        self.assertEqual(sorted(avec["id"]), sorted(sans["id"]))

    def test_filtre_par_genre(self):
        resultats = rechercher(self.livres, "", "Fantasy", index_genre=self.index)
        self.assertGreater(len(resultats), 0)
        self.assertTrue(all("Fantasy" in g for g in resultats["genres"]))

    def test_suggestions_pour_faute_de_frappe(self):
        propositions = suggestions(self.livres, "hungr gaemes", titres_uniques=self.titres)
        self.assertIn("The Hunger Games", propositions["titre"].tolist())

    # --- Fiche et livre introuvable ----------------------------------------
    def test_livre_introuvable_ne_plante_pas(self):
        self.assertIsNone(self.moteur.livre("identifiant-inexistant"))
        self.assertTrue(self.moteur.similaires("identifiant-inexistant", 5).empty)
        self.assertTrue(self.moteur.pour_favoris(["identifiant-inexistant"], 5).empty)

    # --- Recommandations ----------------------------------------------------
    def test_cinq_similaires_sans_le_livre_lui_meme(self):
        reco = self.moteur.similaires(self.hunger, n=5)
        self.assertEqual(len(reco), 5)
        self.assertNotIn(self.hunger, reco["id"].tolist())

    def test_pas_de_doublon_dans_les_recommandations(self):
        reco = self.moteur.similaires(self.hunger, n=5)
        cles = (reco["titre"].map(normaliser) + "|" + reco["auteur"].map(normaliser)).tolist()
        self.assertEqual(len(cles), len(set(cles)))
        self.assertNotIn(normaliser("The Hunger Games") + "|" + normaliser("Suzanne Collins"), cles)

    def test_similarite_entre_0_et_100(self):
        reco = self.moteur.similaires(self.hunger, n=5)
        self.assertTrue(reco["similarite"].between(0, 100).all())

    def test_recommandations_pour_favoris_excluent_les_favoris(self):
        favoris = self.livres["id"].iloc[:3].tolist()
        reco = self.moteur.pour_favoris(favoris, n=8)
        self.assertGreater(len(reco), 0)
        self.assertFalse(set(reco["id"]) & set(favoris))

    def test_decouverte_triee_par_popularite(self):
        reco = self.moteur.decouverte(["Fantasy"], n=10)
        self.assertEqual(len(reco), 10)
        scores = reco["popularite"].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all("Fantasy" in g for g in reco["genres"]))

    def test_decouverte_avec_graine_est_reproductible(self):
        a = self.moteur.decouverte(["Fantasy"], n=5, graine=42)
        b = self.moteur.decouverte(["Fantasy"], n=5, graine=42)
        self.assertEqual(a["id"].tolist(), b["id"].tolist())

    def test_livre_sans_voisin_utile_renvoie_liste_vide(self):
        sans_signal = int(np.flatnonzero(self.moteur.similarites.max(axis=1) <= 0)[0])
        identifiant = self.livres.iloc[sans_signal]["id"]
        self.assertTrue(self.moteur.similaires(identifiant, 5).empty)


class TestsSansModele(unittest.TestCase):
    """Tests des fonctions pures, sans dépendre du modèle."""

    def test_nettoyage_supprime_doublons_et_titres_vides(self):
        brut = pd.DataFrame({
            "bookId": ["1-a", "1-a", "2-b", "3-c"],
            "title": ["Livre A", "Livre A", "", "Livre C"],
            "author": ["Auteur X", "Auteur X", "Auteur Y", "Auteur Z"],
            "description": [None, None, "Texte", "Autre"],
            "rating": [4.0, 4.0, 3.0, 0.0],
            "numRatings": [10, 10, 5, 0],
            "genres": ["['Fantasy']", "['Fantasy']", "['Romance']", "[]"],
            "setting": ["[]"] * 4, "characters": ["[]"] * 4,
            "pages": [100, 100, None, None], "publishDate": ["01/02/10"] * 4,
            "firstPublishDate": [None] * 4, "language": ["English"] * 4,
            "publisher": [None] * 4, "bookFormat": [None] * 4, "series": [None] * 4,
            "likedPercent": [None] * 4, "coverImg": [None, None, "", "https://x/y.jpg"],
        })
        propre = nettoyer(brut)
        self.assertEqual(sorted(propre["id"]), ["1-a", "3-c"])
        # Une note de 0 signifie « non noté » : elle doit être manquante, pas 0.
        self.assertTrue(pd.isna(propre.set_index("id").loc["3-c", "note"]))

    def test_vers_liste_ne_plante_pas_sur_texte_invalide(self):
        self.assertEqual(vers_liste("pas une liste"), [])
        self.assertEqual(vers_liste(None), [])
        self.assertEqual(vers_liste("['A', 'B']"), ["A", "B"])

    def test_note_manquante_n_est_pas_affichee_comme_zero(self):
        self.assertEqual(note_texte(pd.NA), "Non noté")
        self.assertEqual(note_texte(4.5), "4,50 / 5")

    def test_couverture_absente_donne_image_de_remplacement(self):
        self.assertTrue(url_couverture("").startswith("data:image/svg+xml"))
        self.assertTrue(url_couverture(None).startswith("data:image/svg+xml"))
        self.assertEqual(url_couverture("https://exemple.org/c.jpg"), "https://exemple.org/c.jpg")

    def test_description_absente_ou_longue(self):
        self.assertIn("Pas de description", resume(""))
        long = "mot " * 100
        self.assertLessEqual(len(resume(long)), 175)
        self.assertTrue(resume(long).endswith("…"))


if __name__ == "__main__":
    unittest.main()
