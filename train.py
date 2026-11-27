"""Prépare BookReco une seule fois : nettoyage du dataset puis entraînement du modèle.

Usage :
    python train.py

L'application ne réentraîne rien : elle charge models/book_recommender.pkl.
"""

from __future__ import annotations

import time

from src.data_preprocessing import DONNEES_PROPRES, charger_brut, nettoyer, sauver
from src.recommendation import MODELE_PATH, entrainer, sauver_modele


def main() -> None:
    debut = time.perf_counter()

    print("1/3 Nettoyage du dataset...")
    propre = nettoyer(charger_brut())
    sauver(propre)
    print(f"    {len(propre)} livres -> {DONNEES_PROPRES}")

    print("2/3 Entraînement (TF-IDF + NearestNeighbors, cosinus)...")
    modele = entrainer(propre)

    print("3/3 Sauvegarde du modèle...")
    sauver_modele(modele)
    taille = MODELE_PATH.stat().st_size / 1_000_000
    print(f"    {MODELE_PATH} ({taille:.1f} Mo)")
    print(f"Terminé en {time.perf_counter() - debut:.0f} s.")


if __name__ == "__main__":
    main()
