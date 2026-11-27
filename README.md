# BookReco — recommandation de livres

Application web Python (Streamlit) pour découvrir des livres de tous genres :
recherche par titre, auteur ou genre, fiches détaillées, recommandations de livres
similaires, mode découverte, favoris, populaires, historique et tableau de bord.

Dataset : 52 478 livres (Goodreads « Best Books Ever »), 52 383 après nettoyage.

## Installation

```bash
pip install -r requirements.txt
```

## Préparation (une seule fois)

```bash
python train.py
```

Cette commande nettoie `data/books_original.csv`, écrit `data/books_clean.csv`
et entraîne le modèle (TF-IDF + NearestNeighbors en similarité cosinus) dans
`models/book_recommender.pkl`. Elle prend environ 2 minutes. L'application
ne réentraîne rien : elle charge le modèle enregistré.

## Lancement

```bash
python -m streamlit run app.py
```

Le navigateur s'ouvre sur <http://localhost:8501>.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Structure

```text
BOOK/
├── app.py                    interface Streamlit (pages, mise en forme, thème)
├── train.py                  préparation : nettoyage + entraînement du modèle
├── src/
│   ├── data_preprocessing.py nettoyage : doublons, valeurs manquantes, types
│   ├── recommendation.py     moteur : TF-IDF, NearestNeighbors, mode similaire et découverte
│   ├── search.py             recherche, suggestions (fautes de frappe), filtres par genre
│   └── affichage.py          cartes, couvertures de remplacement, notes, résumés
├── data/
│   ├── books_original.csv    dataset brut
│   └── books_clean.csv       dataset nettoyé (écrit par train.py)
├── models/
│   └── book_recommender.pkl  modèle entraîné (joblib)
├── assets/                   logo et image pour les livres sans couverture
├── tests/test_bookreco.py    tests unitaires
└── .streamlit/config.toml    palette : bleu nuit, doré, crème, vert foncé
```

## Principes

- **Pas d'invention** : une note absente est affichée « Non noté » (jamais 0),
  une description absente est signalée, une couverture absente est remplacée
  par une image dédiée.
- **Pas de doublon** : un même livre (titre + auteur) n'est proposé qu'une fois,
  et le livre consulté n'apparaît jamais dans ses propres recommandations.
- **Similarité** : le texte de chaque livre combine genres (pondérés), cadre,
  personnages, auteur et description. Le pourcentage affiché est la similarité
  cosinus de ce contenu.
- **Popularité** : moyenne bayésienne, pour qu'une note élevée sur peu d'avis
  ne batte pas une note très bonne sur des milliers d'avis.

## Limites connues

- Les couvertures viennent du serveur d'images de Goodreads : elles ne s'affichent
  qu'avec une connexion Internet.
- Le fichier `models/book_recommender.pkl` fait environ 80 Mo : pensez à ne pas le
  versionner sans Git LFS.
- Les recherches se lancent à la validation (Entrée) ; Streamlit ne propose pas
  nativement de suggestions à chaque frappe.
- Les comptes utilisateurs ne sont pas implémentés : les favoris et l'historique
  sont conservés pendant la session seulement.
