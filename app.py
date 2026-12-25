"""
app.py - Streamlit GUI of the content-based anime recommender.

Run:   streamlit run app.py

The GUI loads the artefacts written by anime_recommender.ipynb (folder
models/) and calls the same functions of recommender.py that were used for
the evaluation, so it uses exactly the model described in the report.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

import recommender as R

st.set_page_config(page_title="Anime Recommender", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------
# Load model artefacts once (cached between interactions)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model ...")
def load():
    X, catalog, users, config = R.load_artifacts()
    mask = R.candidate_mask(catalog, config["min_members"])
    return X, catalog, users, config, mask


if not os.path.exists(os.path.join(R.MODEL_DIR, "config.json")):
    st.error("Model artefacts not found. Run anime_recommender.ipynb first "
             "(it writes the models/ folder).")
    st.stop()

X, catalog, users, config, mask = load()


def item_card(rank: int, i: int, score: float, extra: str = ""):
    """Display one recommended anime with its main content features."""
    row = catalog.iloc[i]
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        title = row["Name"]
        if isinstance(row["English name"], str) and row["English name"] != row["Name"]:
            title += f"  ·  *{row['English name']}*"
        c1.markdown(f"**{rank}. {title}**")
        c2.markdown(f"<div style='text-align:right'>similarity<br><b>{score:.3f}</b></div>",
                    unsafe_allow_html=True)
        year = "" if pd.isna(row["Year"]) else f"{int(row['Year'])} · "
        eps = "" if pd.isna(row["Episodes"]) else f"{int(row['Episodes'])} ep. · "
        score_txt = "n/a" if pd.isna(row["Score"]) else f"{row['Score']:.2f}"
        st.caption(f"**Genres:** {row['Genres']}  \n"
                   f"**Type:** {row['Type']} · {eps}{year}**Source:** {row['Source']} · "
                   f"**Studio:** {row['Studios']} · **MAL score:** {score_txt}")
        if extra:
            st.markdown(extra)
        syn = row["synopsis"] or "(no synopsis available)"
        st.caption(syn[:220] + ("..." if len(syn) > 220 else ""))


# --------------------------------------------------------------------------
# Sidebar: model information
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Model")
    st.write("Content-based filtering: TF-IDF synopsis + genres + title + "
             "metadata vectors, cosine similarity, rating-weighted user profile.")
    w = config["weights"]
    st.dataframe(pd.DataFrame({"weight": w}), width="stretch")
    st.write(f"Profile scheme: `{config['scheme']}`  \n"
             f"Candidate floor: ≥ {config['min_members']:,} MAL members  \n"
             f"Catalogue: {len(catalog):,} anime · Users: {len(users):,}")
    st.write("Test-set metrics (top-5):")
    st.dataframe(pd.DataFrame({"value": config["test_metrics"]}).rename(
        index={"P@5": "Precision@5", "R@5": "Recall@5", "AP@5": "MAP@5"}),
        width="stretch")
    apply_floor = st.checkbox("Apply popularity floor to candidates", value=True)

active_mask = mask if apply_floor else None

st.title("🎬 Content-Based Anime Recommender")
tab_user, tab_item = st.tabs(["Recommendations for a user", "Similar anime (item-to-item)"])

# --------------------------------------------------------------------------
# Tab 1: user-based recommendations
# --------------------------------------------------------------------------
with tab_user:
    st.write("Enter a **user ID** from the MyAnimeList ratings data "
             f"(0 – {int(users.user_ids.max()):,}). The system recommends 5 new "
             "anime that are most similar to what the user rated highly.")
    c1, c2 = st.columns([2, 1])
    # optional deep link: http://localhost:8501/?user=579 runs the query directly
    url_user = st.query_params.get("user", "")
    raw_id = c1.text_input("User ID", value=url_user, placeholder="e.g. 0, 17, 1234")
    c2.write(""); c2.write("")
    go = c2.button("Recommend", type="primary", width="stretch") or bool(url_user)

    if go:
        raw_id = raw_id.strip()
        if not raw_id.isdigit():
            st.error("Invalid input: the user ID must be a non-negative integer.")
        else:
            uid = int(raw_id)
            found = users.lookup(uid)
            if found is None or len(found[0]) == 0:
                st.warning(f"Unknown user: ID {uid} has no ratings in the dataset. "
                           "Please try another ID.")
            else:
                items, ratings = found
                recs = R.recommend_for_user(X, catalog, items, ratings, k=R.TOP_K,
                                            scheme=config["scheme"], mask=active_mask)
                left, right = st.columns([3, 2])
                with left:
                    st.subheader(f"Top-5 recommendations for user {uid}")
                    if recs.empty:
                        st.info("This user has already rated every title in "
                                "the candidate set.")
                    for rank, r in enumerate(recs.itertuples(), 1):
                        because = catalog.Name.iloc[r.because_item]
                        item_card(rank, r.item, r.score,
                                  f"🔗 *Because you liked* **{because}** "
                                  f"(similarity {r.because_sim:.2f})")
                with right:
                    st.subheader("User profile")
                    st.write(f"{len(items):,} rated anime · mean rating "
                             f"{ratings.mean():.2f} · liked (≥8): "
                             f"{int((ratings >= R.RELEVANCE_THRESHOLD).sum()):,}")
                    hist = pd.DataFrame({
                        "Anime": catalog.Name.values[items],
                        "Genres": catalog.Genres.values[items],
                        "Rating": ratings}).sort_values("Rating", ascending=False)
                    st.dataframe(hist.head(15), hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Tab 2: item-to-item recommendations
# --------------------------------------------------------------------------
with tab_item:
    st.write("Select an anime; the system returns the 5 most similar titles.")
    order = np.argsort(-catalog.Members.to_numpy()).tolist()  # popular first

    def label(i: int) -> str:
        """Title plus year, so titles that share a name can be told apart."""
        year = catalog.Year.iloc[i]
        return catalog.Name.iloc[i] + ("" if pd.isna(year) else f" ({int(year)})")

    # options are row indices, so a title that shares its name with another
    # one still selects its own row
    choice = st.selectbox("Anime", options=order, index=None, format_func=label,
                          placeholder="Start typing a title ...")
    if st.button("Find similar", type="primary"):
        if choice is None:
            st.error("Please select an anime first.")
        else:
            i = int(choice)
            st.caption(f"Selected: **{label(i)}** — {catalog.Genres.iloc[i]}")
            res = R.similar_items(X, i, R.TOP_K, mask=active_mask)
            for rank, r in enumerate(res.itertuples(), 1):
                item_card(rank, r.item, r.score)
