"""
recommender.py
==============
Core library of the content-based anime recommendation system.

The same functions are used by
  * anime_recommender.ipynb  - step-by-step analysis, training and evaluation
  * app.py                   - Streamlit graphical user interface (GUI)
so the GUI always uses exactly the model and methods described in the report.

Pipeline
--------
1. Load the raw CSV files of the "Anime Recommendation Database 2020".
2. Pre-process items (missing values, duplicates, text cleaning) and ratings.
3. Vectorise item content into four feature blocks
      synopsis  : TF-IDF of the cleaned, stemmed synopsis (uni+bi-grams)
      genres    : multi-hot genre vector
      title     : TF-IDF of title words (captures franchises / sequels)
      meta      : one-hot media type + one-hot source + multi-hot studios
   Every block is L2-normalised and multiplied by sqrt(weight), so the cosine
   similarity of two items is a weighted average of the per-block cosines.
4. Build a user profile as a rating-weighted sum of the vectors of the items
   the user rated in the TRAINING data.
5. Score every catalogue item by its cosine similarity to the profile,
   remove items the user already rated, rank, and return the top-5.
6. Evaluate with Precision@K, Recall@K and MAP@K on held-out test ratings.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

# --------------------------------------------------------------------------
# Paths and global settings
# --------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

RELEVANCE_THRESHOLD = 8   # a rating >= 8 (out of 10) counts as "liked"
TOP_K = 5                 # the system returns five recommendations
SEED = 42                 # global random seed for reproducibility

BLOCKS = ("synopsis", "genres", "title", "meta")
DEFAULT_WEIGHTS = {"synopsis": 1.0, "genres": 1.0, "title": 0.5, "meta": 0.5}

# Extra stop words that are frequent in synopses but carry no content.
EXTRA_STOP_WORDS = {
    "anime", "series", "episode", "episodes", "season", "story", "new",
    "source", "written", "mal", "rewrite", "film", "movie", "special",
    "ova", "ona", "tv", "year", "years", "time", "day", "life", "world",
}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS)
_STEMMER = SnowballStemmer("english")
_TOKEN_RE = re.compile(r"[a-z]+")


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def load_raw_data(data_dir: str = DATA_DIR, load_ratings: bool = True):
    """Read anime.csv, anime_with_synopsis.csv and rating_complete.csv."""
    anime = pd.read_csv(os.path.join(data_dir, "anime.csv"), encoding="utf-8")
    synopsis = pd.read_csv(os.path.join(data_dir, "anime_with_synopsis.csv"),
                           encoding="utf-8")
    ratings = None
    if load_ratings:
        # pyarrow engine + compact dtypes: 57.6 M rows load in a few seconds
        ratings = pd.read_csv(
            os.path.join(data_dir, "rating_complete.csv"),
            dtype={"user_id": "int32", "anime_id": "int32", "rating": "int8"},
            engine="pyarrow",
        )
    return anime, synopsis, ratings


# --------------------------------------------------------------------------
# 2. Pre-processing
# --------------------------------------------------------------------------
def strip_boilerplate(text) -> str:
    """Remove MAL boilerplate such as '(Source: ANN)' and placeholder texts."""
    if not isinstance(text, str):
        return ""                                   # missing synopsis
    if "no synopsis" in text.lower():
        return ""                                   # placeholder synopsis
    text = re.sub(r"\(source:[^)]*\)", " ", text, flags=re.I)
    text = re.sub(r"\[written by mal rewrite\]", " ", text, flags=re.I)
    return text.strip()


def preprocess_text(text: str, stem: bool = True) -> str:
    """Lower-case, drop punctuation/digits, tokenise, remove stop words, stem."""
    tokens = _TOKEN_RE.findall(str(text).lower())    # lowercasing + tokenising
    tokens = [t for t in tokens if len(t) > 2 and t not in STOP_WORDS]
    if stem:
        tokens = [_STEMMER.stem(t) for t in tokens]
    return " ".join(tokens)


def split_list(value) -> list[str]:
    """'Action, Comedy' -> ['action', 'comedy'];  NaN / 'Unknown' -> []."""
    if not isinstance(value, str) or value.strip().lower() in {"", "unknown"}:
        return []
    return [v.strip().lower() for v in value.split(",") if v.strip()]


def build_catalog(anime: pd.DataFrame, synopsis: pd.DataFrame) -> pd.DataFrame:
    """Merge the two item tables and clean every content feature.

    * anime_with_synopsis.csv already excludes adult (Hentai) titles, so it is
      used as the item catalogue; metadata comes from anime.csv.
    * The literal string 'Unknown' is treated as a missing value.
    * Duplicate MAL_IDs are removed.
    """
    meta_cols = ["MAL_ID", "English name", "Type", "Episodes", "Source",
                 "Studios", "Rating", "Members", "Aired"]
    df = (synopsis.rename(columns={"sypnopsis": "synopsis"})
                  .merge(anime[meta_cols], on="MAL_ID", how="left")
                  .drop_duplicates("MAL_ID")
                  .reset_index(drop=True))

    # 'Unknown' -> NaN for the categorical / numeric metadata
    for col in ["Score", "English name", "Type", "Episodes", "Source",
                "Studios", "Rating"]:
        df[col] = df[col].replace("Unknown", np.nan)
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["Episodes"] = pd.to_numeric(df["Episodes"], errors="coerce")
    df["Members"] = pd.to_numeric(df["Members"], errors="coerce").fillna(0).astype(int)
    df["Year"] = pd.to_numeric(df["Aired"].astype(str).str.extract(r"(\d{4})")[0],
                               errors="coerce")

    # textual content
    df["synopsis"] = df["synopsis"].map(strip_boilerplate)
    df["has_synopsis"] = df["synopsis"].str.len() > 0
    df["syn_clean"] = df["synopsis"].map(preprocess_text)
    df["title_clean"] = (df["Name"].fillna("") + " " + df["English name"].fillna("")
                         ).map(lambda s: preprocess_text(s, stem=False))

    # list-valued categorical features
    df["genre_list"] = df["Genres"].map(split_list)
    df["studio_list"] = df["Studios"].map(split_list)
    return df


def clean_ratings(ratings: pd.DataFrame, catalog: pd.DataFrame):
    """Keep valid ratings of catalogue items and map anime_id -> row index.

    Returns a DataFrame with columns user_id, item (row index in the
    catalogue, int16) and rating (int8).
    """
    lookup = np.full(int(max(ratings["anime_id"].max(), catalog["MAL_ID"].max())) + 1,
                     -1, dtype=np.int32)
    lookup[catalog["MAL_ID"].to_numpy()] = np.arange(len(catalog), dtype=np.int32)
    item = lookup[ratings["anime_id"].to_numpy()]
    valid = (item >= 0) & ratings["rating"].between(1, 10).to_numpy()
    out = pd.DataFrame({
        "user_id": ratings["user_id"].to_numpy()[valid],
        "item": item[valid].astype(np.int16),
        "rating": ratings["rating"].to_numpy()[valid],
    })
    out = out.drop_duplicates(["user_id", "item"], keep="last")
    return out.sort_values(["user_id", "item"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Feature vectorisation
# --------------------------------------------------------------------------
class ContentModel:
    """Turns the catalogue into L2-normalised feature blocks and combines them."""

    def __init__(self, max_features: int = 40000, ngram_range=(1, 2),
                 min_df: int = 2, max_df: float = 0.5):
        self.syn_vectorizer = TfidfVectorizer(
            ngram_range=ngram_range, min_df=min_df, max_df=max_df,
            max_features=max_features, sublinear_tf=True, token_pattern=r"\S+")
        self.title_vectorizer = TfidfVectorizer(min_df=2, max_df=0.2,
                                                token_pattern=r"\S+")
        self.genre_binarizer = MultiLabelBinarizer(sparse_output=True)
        self.studio_binarizer = MultiLabelBinarizer(sparse_output=True)
        self.blocks: dict[str, sp.csr_matrix] = {}
        self.feature_names: dict[str, np.ndarray] = {}

    @staticmethod
    def _one_hot(values: pd.Series):
        """One-hot encode a single categorical column; NaN -> all-zero row."""
        cats = sorted(values.dropna().unique())
        index = {c: i for i, c in enumerate(cats)}
        rows = [r for r, v in enumerate(values) if v in index]
        cols = [index[v] for v in values if v in index]
        mat = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                            shape=(len(values), len(cats)))
        return mat, np.array(cats, dtype=object)

    def fit(self, catalog: pd.DataFrame) -> "ContentModel":
        """Fit all vectorisers on the item catalogue (no rating data is used)."""
        syn = self.syn_vectorizer.fit_transform(catalog["syn_clean"])
        title = self.title_vectorizer.fit_transform(catalog["title_clean"])
        genres = self.genre_binarizer.fit_transform(catalog["genre_list"])
        studios = self.studio_binarizer.fit_transform(catalog["studio_list"])
        type_oh, type_names = self._one_hot(catalog["Type"])
        src_oh, src_names = self._one_hot(catalog["Source"])
        meta = sp.hstack([type_oh, src_oh, studios]).tocsr()

        raw = {"synopsis": syn, "genres": genres, "title": title, "meta": meta}
        # each block is L2-normalised row-wise -> block cosine = dot product
        self.blocks = {k: normalize(sp.csr_matrix(v, dtype=np.float32))
                       for k, v in raw.items()}
        self.feature_names = {
            "synopsis": self.syn_vectorizer.get_feature_names_out(),
            "genres": self.genre_binarizer.classes_,
            "title": self.title_vectorizer.get_feature_names_out(),
            "meta": np.concatenate([["type=" + t for t in type_names],
                                    ["source=" + s for s in src_names],
                                    ["studio=" + s for s in self.studio_binarizer.classes_]]),
        }
        return self

    def combine(self, weights: dict | None = None) -> sp.csr_matrix:
        """Concatenate the weighted blocks into one item-feature matrix.

        Block b is scaled by sqrt(w_b / sum(w)), therefore the dot product of
        two item rows is the weighted average of the per-block cosines:
            sim(i, j) = sum_b w_b cos_b(i, j) / sum_b w_b .
        An item that lacks a block (e.g. no synopsis) gets zero similarity
        for that block instead of having its other blocks inflated by a
        global re-normalisation.
        """
        weights = weights or DEFAULT_WEIGHTS
        total = sum(weights.get(b, 0) for b in BLOCKS)
        parts = [np.sqrt(weights[b] / total) * self.blocks[b]
                 for b in BLOCKS if weights.get(b, 0) > 0]
        return sp.hstack(parts).tocsr().astype(np.float32)


# --------------------------------------------------------------------------
# 4. Recommendation
# --------------------------------------------------------------------------
PROFILE_SCHEMES = ("positive", "centered", "centered_pos")


def profile_weights(ratings: np.ndarray, scheme: str = "centered",
                    threshold: int = RELEVANCE_THRESHOLD) -> np.ndarray:
    """Weight of every rated item inside the user profile.

    positive     : 1 for ratings >= threshold, 0 otherwise
    centered     : rating - user mean (disliked items push the profile away)
    centered_pos : max(rating - user mean, 0)
    If a scheme gives an all-zero vector (e.g. constant ratings), the user's
    highest-rated items are used with weight 1.
    """
    r = ratings.astype(np.float32)
    if scheme == "positive":
        w = (r >= threshold).astype(np.float32)
    elif scheme == "centered":
        w = r - r.mean()
    elif scheme == "centered_pos":
        w = np.maximum(r - r.mean(), 0)
    else:
        raise ValueError(f"unknown scheme {scheme}")
    if not np.any(w > 0):
        w = (r == r.max()).astype(np.float32)
    return w


def user_profile(X: sp.csr_matrix, items: np.ndarray, ratings: np.ndarray,
                 scheme: str = "centered") -> np.ndarray:
    """Rating-weighted sum of item vectors, L2-normalised (dense 1-D array)."""
    w = profile_weights(ratings, scheme)
    p = np.asarray(X[items].T @ w).ravel()
    norm = np.linalg.norm(p)
    return p / norm if norm > 0 else p


def candidate_mask(catalog: pd.DataFrame, min_members: int = 0) -> np.ndarray:
    """Items allowed to be recommended (optional popularity floor)."""
    return (catalog["Members"].to_numpy() >= min_members)


def recommend_for_user(X, catalog, items, ratings, k: int = TOP_K,
                       scheme: str = "centered", mask: np.ndarray | None = None):
    """Top-k unseen items for a user + the liked item that explains each one.

    Returns a DataFrame with the item index, cosine score and 'because' title.
    It has fewer than k rows if the user has fewer than k eligible items left.
    """
    items = np.asarray(items, dtype=np.int64)
    ratings = np.asarray(ratings)
    p = user_profile(X, items, ratings, scheme)
    scores = X @ p                                       # cosine similarity
    scores[items] = -np.inf                              # exclude seen items
    if mask is not None:
        scores[~mask] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]                  # rank candidates
    top = top[np.isfinite(scores[top])]                  # drop excluded items

    # explanation: most similar positively weighted item of the profile
    w = profile_weights(ratings, scheme)
    liked = items[w > 0]
    sims = (X[top] @ X[liked].T).toarray()               # k x |liked|
    because = liked[sims.argmax(axis=1)]
    return pd.DataFrame({"item": top, "score": scores[top],
                         "because_item": because,
                         "because_sim": sims.max(axis=1)})


def similar_items(X, idx: int, k: int = TOP_K, mask: np.ndarray | None = None):
    """Item-to-item recommendation: the k items most similar to item idx."""
    scores = np.asarray((X @ X[idx].T).todense()).ravel()
    scores[idx] = -np.inf                                # exclude the item itself
    if mask is not None:
        scores[~mask] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return pd.DataFrame({"item": top, "score": scores[top]})


# --------------------------------------------------------------------------
# 5. Train / test split and evaluation
# --------------------------------------------------------------------------
@dataclass
class UserItems:
    """Compressed (CSR-like) storage of the ratings of many users."""
    user_ids: np.ndarray   # original user_id of every row
    indptr: np.ndarray     # ratings of user u are in [indptr[u], indptr[u+1])
    items: np.ndarray
    ratings: np.ndarray

    @classmethod
    def from_frame(cls, df: pd.DataFrame, user_ids: np.ndarray | None = None):
        df = df.sort_values("user_id", kind="stable")
        uids = np.unique(df["user_id"].to_numpy()) if user_ids is None else np.asarray(user_ids)
        codes = np.searchsorted(uids, df["user_id"].to_numpy())
        indptr = np.concatenate([[0], np.cumsum(np.bincount(codes, minlength=len(uids)))])
        return cls(uids, indptr.astype(np.int64), df["item"].to_numpy(),
                   df["rating"].to_numpy())

    def __len__(self):
        return len(self.user_ids)

    def get(self, u: int):
        s, e = self.indptr[u], self.indptr[u + 1]
        return self.items[s:e], self.ratings[s:e]

    def lookup(self, user_id: int):
        """Ratings of an original user_id, or None if the user is unknown."""
        u = np.searchsorted(self.user_ids, user_id)
        if u >= len(self.user_ids) or self.user_ids[u] != user_id:
            return None
        return self.get(u)


def assign_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = SEED) -> np.ndarray:
    """Randomly assign every rating of every user to one of n_folds folds.

    Ratings are shuffled inside each user and dealt round-robin, so each fold
    holds ~1/n_folds of every user's ratings (per-user stratified split).
    """
    rng = np.random.default_rng(seed)
    users = df["user_id"].to_numpy()
    order = np.lexsort((rng.random(len(df)), users))
    pos = np.empty(len(df), dtype=np.int64)
    sorted_users = users[order]
    start = np.r_[0, np.flatnonzero(np.diff(sorted_users)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(df)]))
    pos[order] = np.arange(len(df)) - first
    return (pos % n_folds).astype(np.int8)


def train_test_split_per_user(df: pd.DataFrame, test_size: float = 0.2,
                              seed: int = SEED):
    """80/20 split of every user's ratings (fold 0 of a 5-fold assignment)."""
    folds = assign_folds(df, int(round(1 / test_size)), seed)
    return df[folds != 0].copy(), df[folds == 0].copy()


def _metrics_for_user(ranked: np.ndarray, relevant: set, k_list):
    out = {}
    hits = np.array([i in relevant for i in ranked], dtype=np.float32)
    n_rel = len(relevant)
    for k in k_list:
        h = hits[:k]
        prec_at_i = np.cumsum(h) / np.arange(1, k + 1)
        out[f"P@{k}"] = h.sum() / k
        out[f"R@{k}"] = h.sum() / n_rel
        out[f"AP@{k}"] = (prec_at_i * h).sum() / min(k, n_rel)
        dcg = (h / np.log2(np.arange(2, k + 2))).sum()
        idcg = (1 / np.log2(np.arange(2, min(k, n_rel) + 2))).sum()
        out[f"nDCG@{k}"] = dcg / idcg
    return out


def content_scorer(X: sp.csr_matrix, scheme: str = "centered"):
    """Returns f(train, users) -> dense score matrix (|users| x n_items)."""
    def score(train: UserItems, users: np.ndarray) -> np.ndarray:
        rows, cols, vals = [], [], []
        for r, u in enumerate(users):
            it, ra = train.get(u)
            w = profile_weights(ra, scheme)
            rows.append(np.full(len(it), r)); cols.append(it); vals.append(w)
        W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(users), X.shape[0]))
        P = (W @ X).toarray()                                # profiles
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        return np.ascontiguousarray((X @ P.T).T)             # cosine scores
    return score


def popularity_scorer(popularity: np.ndarray):
    """Non-personalised baseline: rank items by training popularity."""
    def score(train, users):
        return np.tile(popularity.astype(np.float32), (len(users), 1))
    return score


def random_scorer(n_items: int, seed: int = SEED):
    """Random baseline."""
    rng = np.random.default_rng(seed)

    def score(train, users):
        return rng.random((len(users), n_items), dtype=np.float32)
    return score


def evaluate(scorer, train: UserItems, test: UserItems, k_list=(5, 10, 20),
             threshold: int = RELEVANCE_THRESHOLD, mask: np.ndarray | None = None,
             batch: int = 512, return_per_user: bool = False):
    """Precision@K, Recall@K, MAP@K and nDCG@K averaged over test users.

    A test item is relevant if the user rated it >= threshold.  Users without
    a relevant test item are skipped.  Items seen in training are excluded.
    train and test must share the same user order.
    """
    assert np.array_equal(train.user_ids, test.user_ids)
    kmax = max(k_list)
    eligible = np.array([np.any(test.get(u)[1] >= threshold) for u in range(len(test))])
    users = np.flatnonzero(eligible)
    per_user, rec_items = [], []
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = scorer(train, ub)
        if mask is not None:
            S[:, ~mask] = -np.inf
        for r, u in enumerate(ub):
            S[r, train.get(u)[0]] = -np.inf                 # exclude seen items
        top = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), 1), 1)
        for r, u in enumerate(ub):
            ti, tr = test.get(u)
            relevant = set(ti[tr >= threshold].tolist())
            per_user.append(_metrics_for_user(top[r], relevant, k_list))
            rec_items.append(top[r, :TOP_K])
    res = pd.DataFrame(per_user)
    summary = res.mean().to_dict()
    summary["users"] = len(res)
    n_cand = int(mask.sum()) if mask is not None else train.items.max() + 1
    summary["Coverage@5"] = len(np.unique(np.concatenate(rec_items))) / n_cand
    return (summary, res) if return_per_user else summary


# --------------------------------------------------------------------------
# 6. Saving / loading artefacts for the GUI
# --------------------------------------------------------------------------
DISPLAY_COLS = ["MAL_ID", "Name", "English name", "Score", "Genres", "Type",
                "Episodes", "Source", "Studios", "Year", "Members", "synopsis"]


def save_artifacts(X, catalog, all_ratings: UserItems, config: dict,
                   model_dir: str = MODEL_DIR):
    os.makedirs(model_dir, exist_ok=True)
    sp.save_npz(os.path.join(model_dir, "item_matrix.npz"), X)
    catalog[DISPLAY_COLS].to_parquet(os.path.join(model_dir, "catalog.parquet"))
    np.savez(os.path.join(model_dir, "user_ratings.npz"),
             user_ids=all_ratings.user_ids, indptr=all_ratings.indptr,
             items=all_ratings.items, ratings=all_ratings.ratings)
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_artifacts(model_dir: str = MODEL_DIR):
    X = sp.load_npz(os.path.join(model_dir, "item_matrix.npz")).tocsr()
    catalog = pd.read_parquet(os.path.join(model_dir, "catalog.parquet"))
    z = np.load(os.path.join(model_dir, "user_ratings.npz"))
    users = UserItems(z["user_ids"], z["indptr"], z["items"], z["ratings"])
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    return X, catalog, users, config
