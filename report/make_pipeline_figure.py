"""Draws the system architecture / recommendation pipeline figure of the report."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 7})

fig, ax = plt.subplots(figsize=(7.1, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

C_DATA, C_PRE, C_FEAT, C_REC, C_EVAL = "#dce8f5", "#fde9d3", "#e3f1dd", "#efe0f3", "#f6dede"


def box(x, y, w, h, text, color, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=color, ec="#444", lw=0.8))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", weight="bold")
    ax.text(x + w / 2, y + h - 5.4, text, ha="center", va="top", fontsize=5.9, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333"))


# top row: offline model building
box(1, 27, 17, 17, "anime.csv\nanime_with_\nsynopsis.csv\nrating_complete.csv\n(57.6 M ratings)", C_DATA, "Raw data")
box(21, 27, 18, 17, "'Unknown' -> NaN\nboilerplate removal\nlower-case, tokens,\nstop words, stemming\ndrop adult / duplicates", C_PRE, "Pre-processing")
box(42, 27, 19, 17, "synopsis: TF-IDF (1,2-gram)\ngenres: multi-hot\ntitle: TF-IDF\nmeta: type/source/studio\nL2 + block weights", C_FEAT, "Vectorisation")
box(64, 27, 16, 17, "item matrix X\n16,214 x 47,912\nsim = X X$^T$\n(cosine)", C_FEAT, "Item model")
box(83, 27, 16, 17, "80/20 split per user\nvalidation: tuning\ntest: P@5, R@K,\nMAP@5, 5-fold CV", C_EVAL, "Evaluation")

# bottom row: online recommendation
box(1, 3, 17, 18, "user ID (GUI)\nor selected anime", C_DATA, "Input")
box(21, 3, 18, 18, "rated items of user\nw_i = 1 if r_i >= 8\np = sum_i w_i x_i", C_REC, "User profile")
box(42, 3, 19, 18, "s_j = x_j . p / ||p||\nfor every item j", C_REC, "Cosine scoring")
box(64, 3, 16, 18, "drop rated items\npopularity floor\nsort by score", C_REC, "Filter & rank")
box(83, 3, 16, 18, "top-5 anime with\ntitle, genres, type,\nscore, explanation", C_REC, "Output (GUI)")

for x1, x2 in [(18.6, 20.6), (39.6, 41.6), (61.6, 63.6), (80.6, 82.6)]:
    arrow(x1, 35.5, x2, 35.5)
    arrow(x1, 12, x2, 12)
arrow(72, 26.6, 51.5, 21.4)          # item model feeds scoring
arrow(9.5, 26.6, 9.5, 21.4)          # data feeds user input/history
ax.text(50, 45.6, "Offline: model building and evaluation", ha="center", style="italic")
ax.text(50, 23.6, "Online: recommendation generation", ha="center", style="italic")

plt.savefig(os.path.join(OUT, "fig_pipeline.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=200, bbox_inches="tight")
print("pipeline figure written")
