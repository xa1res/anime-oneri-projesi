# Content-Based Anime Recommendation System

Content-based filtering recommender built on the **Anime Recommendation
Database 2020** (MyAnimeList, Kaggle). Given a user ID it returns the 5 anime
that are most similar (cosine similarity of TF-IDF + categorical content
vectors) to the anime the user rated highly. An item-to-item mode returns the
5 anime most similar to a selected title.

## Repository layout

| path | content |
|---|---|
| `recommender.py` | core library: pre-processing, vectorisation, similarity, recommendation, evaluation |
| `anime_recommender.ipynb` | step-by-step notebook: data analysis, tuning, evaluation, figures, model export |
| `app.py` | Streamlit GUI (uses the same `recommender.py` functions) |
| `results/` | tables produced by the notebook (CSV) |
| `report/` | IEEE conference paper (`main.tex`, `main.pdf`) and its figures |
| `tools/build_notebook.py` | script that generated the notebook |

## Setup

1. Python 3.10+ and the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset from Kaggle
   (<https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020>)
   and put these files in `data/`:
   `anime.csv`, `anime_with_synopsis.csv`, `rating_complete.csv`.
   (The data and the generated `models/` folder are not in the repository
   because they exceed GitHub's file-size limit.)

## Run

1. Execute the notebook top to bottom (about 10–15 minutes). It writes the
   figures, the result tables and the model artefacts into `models/`:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace anime_recommender.ipynb
   ```
2. Start the GUI:
   ```bash
   streamlit run app.py
   ```
   Enter a user ID (e.g. `0`) and press **Recommend**, or open the
   *Similar anime* tab and choose a title.
