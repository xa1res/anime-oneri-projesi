"""Generates anime_recommender.ipynb (run once; the notebook is the deliverable)."""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Content-Based Anime Recommendation System

**Dataset:** Anime Recommendation Database 2020 (MyAnimeList, Kaggle)

This notebook builds, tunes and evaluates a content-based filtering recommender
step by step. All reusable logic lives in `recommender.py`, which is imported
here **and** by the GUI (`app.py`), so the GUI uses exactly the same model.

Steps
1. Load the data
2. Data-quality analysis (missing values, duplicates)
3. Pre-processing (items and ratings) and exploratory analysis
4. Feature vectorisation (TF-IDF + categorical encodings)
5. Cosine similarity and item-to-item recommendation
6. Train / validation / test split (80/20 per user)
7. Hyper-parameter selection on the validation users
8. Evaluation on the test users (Precision@5, Recall, MAP) and 5-fold CV
9. Example personalised recommendations
10. Saving the model artefacts used by the GUI
""")

code("""
# ---- Imports and global configuration ------------------------------------
import os, json, time, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import recommender as R          # project library (shared with the GUI)

pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 160)
np.random.seed(R.SEED)

FIG_DIR = os.path.join("report", "figures")   # figures used in the report
RES_DIR = "results"                           # tables / metrics
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 9, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False})

def savefig(name):
    \"\"\"Save the current figure as PDF (for LaTeX) and PNG (for preview).\"\"\"
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=200, bbox_inches="tight")
    plt.show()
""")

md("## 1. Loading the data")
code("""
t0 = time.time()
anime, synopsis, ratings = R.load_raw_data()
print(f"loaded in {time.time() - t0:.1f}s")
print("anime.csv               :", anime.shape)
print("anime_with_synopsis.csv :", synopsis.shape)
print("rating_complete.csv     :", ratings.shape)
anime.head(3)
""")
code("ratings.head()")

md("""
## 2. Data-quality analysis
`anime.csv` encodes missing values with the literal string **"Unknown"**; real
`NaN`s are counted as well. Duplicates are checked on the primary keys.
""")
code("""
quality = pd.DataFrame({
    "Unknown": (anime == "Unknown").sum(),
    "NaN": anime.isna().sum(),
})
quality["missing_%"] = 100 * (quality.Unknown + quality.NaN) / len(anime)
quality = quality[(quality.Unknown + quality.NaN) > 0]
quality.to_csv(os.path.join(RES_DIR, "missing_values.csv"))
quality.sort_values("missing_%", ascending=False).round(2).head(15)
""")
code("""
syn_text = synopsis["sypnopsis"].fillna("")
placeholder = syn_text.str.contains("no synopsis", case=False)
print("missing synopsis (NaN)          :", synopsis["sypnopsis"].isna().sum())
print("placeholder synopsis texts      :", int(placeholder.sum()))
print("duplicate MAL_ID in anime.csv   :", anime.MAL_ID.duplicated().sum())
print("duplicate MAL_ID in synopsis    :", synopsis.MAL_ID.duplicated().sum())
print("duplicate (user, anime) ratings :", ratings.duplicated(["user_id", "anime_id"]).sum())
print("ratings outside 1..10           :", (~ratings.rating.between(1, 10)).sum())
adult = set(anime.MAL_ID) - set(synopsis.MAL_ID)
print("titles only in anime.csv (adult):", len(adult),
      "| of them Hentai:", anime[anime.MAL_ID.isin(adult)].Genres.str.contains("Hentai").sum())
""")

md("""
## 3. Pre-processing
**Items** – `anime_with_synopsis.csv` (which already excludes the adult
*Hentai* titles) is merged with the metadata of `anime.csv`. "Unknown" becomes
NaN; placeholder synopses and boilerplate such as "(Source: ANN)" are removed.
Text is lower-cased, punctuation and digits are dropped, it is tokenised,
English + domain stop words are removed and tokens are Snowball-stemmed.
Genres and studios become lists; "Unknown" categories become empty (they are
*not* treated as a shared category).

**Ratings** – ratings of items outside the catalogue are dropped, duplicates
removed and anime IDs mapped to catalogue row indices.
""")
code("""
t0 = time.time()
catalog = R.build_catalog(anime, synopsis)
rat = R.clean_ratings(ratings, catalog)
print(f"pre-processing took {time.time() - t0:.1f}s")
print("catalogue items                :", len(catalog))
print("items with a usable synopsis   :", int(catalog.has_synopsis.sum()))
print("ratings kept                   :", len(rat), f"({100*len(rat)/len(ratings):.2f}%)")
print("users kept                     :", rat.user_id.nunique())
""")
code("""
# Example of the text cleaning
ex = catalog.loc[catalog.Name == "Cowboy Bebop"].iloc[0]
print("ORIGINAL:\\n", ex.synopsis[:300], "...\\n")
print("CLEANED :\\n", ex.syn_clean[:300], "...")
""")
code("""
# ---- Dataset summary table (Table: dataset description) -------------------
n_users, n_items, n_ratings = rat.user_id.nunique(), len(catalog), len(rat)
per_user = rat.groupby("user_id").size()
summary = pd.DataFrame.from_records([
    ("Source", "MyAnimeList via Kaggle (Anime Recommendation Database 2020)"),
    ("Raw anime titles (anime.csv)", f"{len(anime):,}"),
    ("Catalogue items (after cleaning)", f"{n_items:,}"),
    ("Users (rating_complete.csv)", f"{ratings.user_id.nunique():,}"),
    ("Users after cleaning", f"{n_users:,}"),
    ("Raw ratings", f"{len(ratings):,}"),
    ("Ratings after cleaning", f"{n_ratings:,}"),
    ("Rating scale", "1-10 (explicit)"),
    ("Sparsity", f"{100*(1 - n_ratings/(n_users*n_items)):.2f}%"),
    ("Ratings per user (median / mean)", f"{per_user.median():.0f} / {per_user.mean():.1f}"),
    ("Mean rating", f"{rat.rating.mean():.2f}"),
    ("Distinct genres", f"{len(set(g for l in catalog.genre_list for g in l))}"),
], columns=["Property", "Value"])
summary.to_csv(os.path.join(RES_DIR, "dataset_summary.csv"), index=False)
summary
""")
code("""
# Sample product records (Table: sample records)
sample = catalog.loc[catalog.Name.isin(["Cowboy Bebop", "Death Note",
                     "Shingeki no Kyojin", "Kimi no Na wa.", "Clannad"]),
                     ["MAL_ID", "Name", "Genres", "Type", "Source", "Studios", "Score"]]
sample.to_csv(os.path.join(RES_DIR, "sample_records.csv"), index=False)
sample
""")
code("""
# ---- Exploratory figures ---------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
counts = rat.rating.value_counts().sort_index()
ax[0].bar(counts.index, counts.values / 1e6, color="#3b6ea5")
ax[0].axvline(R.RELEVANCE_THRESHOLD - 0.5, ls="--", c="gray", lw=1)
ax[0].text(R.RELEVANCE_THRESHOLD - 0.4, counts.max() / 1e6 * 0.92, "relevant (>=8)", fontsize=7)
ax[0].set_xlabel("rating"); ax[0].set_ylabel("ratings (millions)")
ax[0].set_xticks(range(1, 11)); ax[0].set_title("(a) Rating distribution")
ax[1].hist(np.log10(per_user.values), bins=50, color="#c26b2f")
ax[1].set_xlabel("log10(ratings per user)"); ax[1].set_ylabel("users")
ax[1].set_title("(b) User activity")
savefig("fig_ratings")

genre_counts = pd.Series([g for l in catalog.genre_list for g in l]).value_counts().head(20)
plt.figure(figsize=(3.4, 3.0))
plt.barh(genre_counts.index[::-1].str.title(), genre_counts.values[::-1], color="#3b6ea5")
plt.xlabel("number of titles"); plt.title("Top-20 genres in the catalogue")
savefig("fig_genres")
""")

md("""
## 4. Feature vectorisation
Four feature blocks are built from item content only (no ratings):

| block | encoding |
|---|---|
| synopsis | TF-IDF, uni+bi-grams, sublinear tf, min_df=2, max_df=0.5, 40k features |
| genres | multi-hot (MultiLabelBinarizer) |
| title | TF-IDF of title words (Japanese + English titles) |
| meta | one-hot media type + one-hot source + multi-hot studios |

Each block is L2-normalised. Block *b* is multiplied by sqrt(w_b / Σw), so the
dot product of two item vectors equals the weighted average of block cosines.
""")
code("""
t0 = time.time()
model = R.ContentModel().fit(catalog)
print(f"vectorisation took {time.time() - t0:.1f}s")
blocks = pd.DataFrame({
    "block": list(model.blocks),
    "dimensions": [m.shape[1] for m in model.blocks.values()],
    "avg non-zeros / item": [round(m.nnz / m.shape[0], 1) for m in model.blocks.values()],
    "items with empty block": [int((np.diff(m.indptr) == 0).sum()) for m in model.blocks.values()],
})
blocks.to_csv(os.path.join(RES_DIR, "feature_blocks.csv"), index=False)
blocks
""")
code("""
# Highest TF-IDF terms of one item
i = catalog.index[catalog.Name == "Death Note"][0]
row = model.blocks["synopsis"][i]
top = np.argsort(-row.toarray().ravel())[:10]
pd.DataFrame({"term": model.feature_names["synopsis"][top],
              "tf-idf": row.toarray().ravel()[top].round(3)})
""")

md("""
## 5. Cosine similarity and item-to-item recommendation
cos(a, b) = a·b / (‖a‖‖b‖). Because each block is unit length, the score of
two items is Σ_b w_b cos_b(a, b) / Σ_b w_b. Below: default weights.
""")
code("""
X_default = model.combine(R.DEFAULT_WEIGHTS)

def show_similar(title, X, k=5):
    i = catalog.index[catalog.Name == title][0]
    res = R.similar_items(X, i, k)
    out = catalog.loc[res.item, ["Name", "Genres", "Type"]].assign(similarity=res.score.round(3).values)
    print(f"Items most similar to: {title}  [{catalog.Genres[i]}]")
    return out.reset_index(drop=True)

show_similar("Death Note", X_default)
""")
code("show_similar(\"Cowboy Bebop\", X_default)")

md("""
## 6. Train / validation / test split
* Users with at least 20 ratings are eligible. Two **disjoint** random user
  samples are drawn: 1,000 *validation* users (hyper-parameter selection) and
  5,000 *test* users (final, independent evaluation).
* For every sampled user the ratings are split **80 % train / 20 % test**
  (random, per user). Profiles are built from the 80 % only; the 20 % is used
  only to compute metrics.
* A held-out item is **relevant** if its rating is ≥ 8.
* The popularity baseline counts ratings of all users *except* the held-out
  ratings, so no test information leaks into it.
""")
code("""
rng = np.random.default_rng(R.SEED)
cnt = rat.groupby("user_id").size()
eligible = cnt[cnt >= 20].index.to_numpy()
picked = rng.choice(eligible, 6000, replace=False)
val_users, test_users = np.sort(picked[:1000]), np.sort(picked[1000:])

def make_split(users, seed=R.SEED):
    sub = rat[rat.user_id.isin(users)]
    tr, te = R.train_test_split_per_user(sub, 0.2, seed)
    return sub, R.UserItems.from_frame(tr, users), R.UserItems.from_frame(te, users), te

val_all, val_tr, val_te, val_te_df = make_split(val_users)
test_all, test_tr, test_te, test_te_df = make_split(test_users)

held_out = pd.concat([val_te_df, test_te_df])
popularity = (np.bincount(rat.item, minlength=len(catalog))
              - np.bincount(held_out.item, minlength=len(catalog)))

split_stats = pd.DataFrame({
    "set": ["validation", "test"],
    "users": [len(val_users), len(test_users)],
    "train ratings": [len(val_tr.items), len(test_tr.items)],
    "test ratings": [len(val_te.items), len(test_te.items)],
    "relevant test ratings (>=8)": [int((val_te.ratings >= 8).sum()), int((test_te.ratings >= 8).sum())],
})
split_stats.to_csv(os.path.join(RES_DIR, "split_stats.csv"), index=False)
split_stats
""")

md("""
## 7. Hyper-parameter selection (validation users only)
Stage A – grid over block weights (synopsis fixed to 1) and the profile
weighting scheme, without a candidate filter.
Stage B – popularity floor on the candidate set (minimum MAL *Members*).
The criterion is **MAP@5**.
""")
code("""
t0 = time.time()
grid = []
for g, t, m, scheme in itertools.product([0, 0.1, 0.25, 0.5], [0, 0.25, 0.5, 1.0],
                                          [0, 0.1, 0.25], R.PROFILE_SCHEMES):
    w = {"synopsis": 1.0, "genres": g, "title": t, "meta": m}
    r = R.evaluate(R.content_scorer(model.combine(w), scheme), val_tr, val_te, k_list=(5,))
    grid.append({**w, "scheme": scheme, "P@5": r["P@5"], "R@5": r["R@5"], "MAP@5": r["AP@5"]})
grid = pd.DataFrame(grid).sort_values("MAP@5", ascending=False)
grid.to_csv(os.path.join(RES_DIR, "validation_grid.csv"), index=False)
print(f"{len(grid)} configurations in {time.time() - t0:.0f}s")
grid.head(10).round(4)
""")
code("""
# Mean MAP@5 of each profile scheme (averaged over all weight settings)
grid.groupby("scheme")[["P@5", "MAP@5"]].agg(["mean", "max"]).round(4)
""")
code("""
best = grid.iloc[0]
best_w = {b: float(best[b]) for b in R.BLOCKS}
best_scheme = best["scheme"]
X = model.combine(best_w)

floor = []
for mm in [0, 1000, 10000, 50000, 100000]:
    mask = R.candidate_mask(catalog, mm)
    r = R.evaluate(R.content_scorer(X, best_scheme), val_tr, val_te, k_list=(5,), mask=mask)
    floor.append({"min_members": mm, "candidates": int(mask.sum()), "P@5": r["P@5"],
                  "R@5": r["R@5"], "MAP@5": r["AP@5"], "Coverage@5": r["Coverage@5"]})
floor = pd.DataFrame(floor)
floor.to_csv(os.path.join(RES_DIR, "validation_floor.csv"), index=False)
best_mm = int(floor.loc[floor["MAP@5"].idxmax(), "min_members"])
print("selected weights:", best_w, "| scheme:", best_scheme, "| min_members:", best_mm)
floor.round(4)
""")

md("""
## 8. Evaluation on the test users
All configurations below are evaluated once on the 5,000 test users.
Baselines: random ranking and global popularity (non-personalised).
Ablations: single feature blocks and the equal-weight combination.
""")
code("""
mask_best = R.candidate_mask(catalog, best_mm)
eq_w = {"synopsis": 1, "genres": 1, "title": 1, "meta": 1}
systems = [
    ("Random", R.random_scorer(len(catalog)), None),
    ("Popularity", R.popularity_scorer(popularity), None),
    ("CB: synopsis only", R.content_scorer(model.combine({"synopsis": 1}), best_scheme), None),
    ("CB: genres only", R.content_scorer(model.combine({"genres": 1}), best_scheme), None),
    ("CB: title only", R.content_scorer(model.combine({"title": 1}), best_scheme), None),
    ("CB: meta only", R.content_scorer(model.combine({"meta": 1}), best_scheme), None),
    ("CB: all blocks, equal weights", R.content_scorer(model.combine(eq_w), best_scheme), None),
    ("CB: tuned weights", R.content_scorer(X, best_scheme), None),
    (f"CB: tuned + floor ({best_mm:,} members)", R.content_scorer(X, best_scheme), mask_best),
]
rows, per_user_final = [], None
for name, scorer, mask in systems:
    s, pu = R.evaluate(scorer, test_tr, test_te, k_list=(5, 10, 20), mask=mask, return_per_user=True)
    rows.append({"system": name, **s})
    per_user_final = pu
results = pd.DataFrame(rows)
results.to_csv(os.path.join(RES_DIR, "test_results.csv"), index=False)
results[["system", "P@5", "R@5", "AP@5", "nDCG@5", "R@10", "R@20", "Coverage@5", "users"]].round(4)
""")
code("""
# ---- Figure: comparison of the main metrics --------------------------------
show = results[~results.system.str.contains("only")].reset_index(drop=True)
labels = show.system.str.replace("CB: ", "CB\\n").str.replace(" + ", "\\n+ ", regex=False)
x = np.arange(len(show)); wd = 0.26
plt.figure(figsize=(7, 2.6))
for j, (m, lab) in enumerate([("P@5", "Precision@5"), ("R@5", "Recall@5"), ("AP@5", "MAP@5")]):
    plt.bar(x + (j - 1) * wd, show[m], wd, label=lab)
plt.xticks(x, labels, fontsize=7); plt.ylabel("score"); plt.legend(frameon=False)
plt.title("Test-set performance (5,000 users, top-5 lists)")
savefig("fig_metrics")

# ---- Figure: metrics as a function of K -----------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
for _, r in results[results.system.isin(["Popularity", "CB: tuned weights", show.system.iloc[-1], "CB: synopsis only"])].iterrows():
    ax[0].plot([5, 10, 20], [r["P@5"], r["P@10"], r["P@20"]], marker="o", label=r.system)
    ax[1].plot([5, 10, 20], [r["R@5"], r["R@10"], r["R@20"]], marker="o", label=r.system)
ax[0].set_xlabel("K"); ax[0].set_ylabel("Precision@K"); ax[0].set_xticks([5, 10, 20])
ax[1].set_xlabel("K"); ax[1].set_ylabel("Recall@K"); ax[1].set_xticks([5, 10, 20])
ax[1].legend(frameon=False, fontsize=6.5)
savefig("fig_at_k")
""")
code("""
# Distribution of per-user Precision@5 for the final system
dist = per_user_final["P@5"].value_counts().sort_index()
print("share of test users with at least one relevant item in the top 5:",
      round((per_user_final["P@5"] > 0).mean(), 4))
dist.rename("users").to_frame().T
""")

md("""
### 5-fold cross-validation (robustness)
Every test user's ratings are divided into 5 folds; each fold is held out once.
""")
code("""
cv_rows = []
for fold in range(5):
    folds = R.assign_folds(test_all, 5, R.SEED)
    tr = R.UserItems.from_frame(test_all[folds != fold], test_users)
    te = R.UserItems.from_frame(test_all[folds == fold], test_users)
    for name, scorer, mask in [systems[1], systems[-2], systems[-1]]:
        s = R.evaluate(scorer, tr, te, k_list=(5,), mask=mask)
        cv_rows.append({"fold": fold + 1, "system": name, "P@5": s["P@5"], "R@5": s["R@5"], "MAP@5": s["AP@5"]})
cv = pd.DataFrame(cv_rows)
cv_summary = cv.groupby("system", sort=False)[["P@5", "R@5", "MAP@5"]].agg(["mean", "std"])
cv.to_csv(os.path.join(RES_DIR, "cv_folds.csv"), index=False)
cv_summary.to_csv(os.path.join(RES_DIR, "cv_summary.csv"))
cv_summary.round(4)
""")

md("## 9. Example: personalised recommendations for one test user")
code("""
uid = int(test_users[7])
items, ratings_u = test_tr.lookup(uid)
liked = pd.DataFrame({"Name": catalog.Name.values[items], "rating": ratings_u}) \\
          .sort_values("rating", ascending=False).head(8)
print(f"user {uid}: {len(items)} training ratings; highest rated:")
print(liked.to_string(index=False))

recs = R.recommend_for_user(X, catalog, items, ratings_u, k=5, scheme=best_scheme, mask=mask_best)
out = catalog.loc[recs.item, ["Name", "Genres", "Type", "Score"]].reset_index(drop=True)
out["similarity"] = recs.score.round(3).values
out["because you liked"] = catalog.Name.values[recs.because_item]
held = dict(zip(*test_te.lookup(uid)))
out["held-out rating"] = [held.get(i, "-") for i in recs.item]
out
""")

md("""
## 10. Save the model artefacts for the GUI
The GUI loads the final item matrix, the cleaned catalogue, the configuration
and the ratings of **all** users (CSR format). In the GUI a user's profile is
built from all of his/her known ratings, exactly as in Section 9.
""")
code("""
all_users = R.UserItems.from_frame(rat)
config = {"weights": best_w, "scheme": best_scheme, "min_members": best_mm,
          "relevance_threshold": R.RELEVANCE_THRESHOLD, "top_k": R.TOP_K,
          "test_metrics": results.set_index("system").iloc[-1][["P@5", "R@5", "AP@5"]].round(4).to_dict()}
R.save_artifacts(X, catalog, all_users, config)
with open(os.path.join(RES_DIR, "final_config.json"), "w") as f:
    json.dump(config, f, indent=2)
print(json.dumps(config, indent=2))
print("artefacts written to", R.MODEL_DIR)
""")
md("""
## Summary
* Content features are turned into a 4-block sparse vector (TF-IDF synopsis,
  genres, title, metadata) and compared with cosine similarity.
* User profiles are rating-weighted sums of the item vectors rated in training.
* The tuned system is evaluated on 5,000 independent test users with
  Precision@5, Recall@K and MAP@5 (plus nDCG and coverage) and 5-fold CV.
* Launch the GUI with `streamlit run app.py`.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "anime_recommender.ipynb"))
print("notebook written")
