"""Compare ways of reading sentiment from phone reviews, using star ratings as the answer key.

Run from the repo folder:  python compare_methods.py
Writes charts/*.png and results/*.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).parent
LABELS = ["Negative", "Neutral", "Positive"]
COLORS = {"Negative": "#ec4647", "Neutral": "#c9c9c9", "Positive": "#257de0"}
INK, MUTED = "#191919", "#666666"
SEED = 0


def load_reviews(path=ROOT / "data.xlsx"):
    """Load the reviews and drop repeats (same wording, ignoring case and punctuation, and same stars)."""
    df = pd.read_excel(path).iloc[:, :5]
    df.columns = ["Product", "Brand", "Price", "Rating", "Review"]
    total = len(df)
    df["Key"] = df["Review"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates(["Key", "Rating"]).reset_index(drop=True)
    df["Actual"] = df["Rating"].map(stars_to_label)
    return df, total


def stars_to_label(stars):
    return "Negative" if stars <= 2 else "Neutral" if stars == 3 else "Positive"


def score_to_label(score, cutoff):
    return "Negative" if score < -cutoff else "Positive" if score > cutoff else "Neutral"


def trained_model_labels(df, seed=SEED):
    """Label each review with a model that did not see it in training (5-fold cross-validation).

    Reviews with the same wording always stay in the same fold.
    """
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(model, df["Review"], df["Actual"], groups=df["Key"], cv=folds)


def label_all(df):
    textblob = df["Review"].map(lambda t: TextBlob(t).sentiment.polarity)
    analyzer = SentimentIntensityAnalyzer()
    vader = df["Review"].map(lambda t: analyzer.polarity_scores(t)["compound"])
    return {
        "Always Positive": pd.Series("Positive", index=df.index),
        "TextBlob (original)": textblob.map(lambda s: score_to_label(s, 0.2)),
        "TextBlob (narrow neutral)": textblob.map(lambda s: score_to_label(s, 0.05)),
        "VADER": vader.map(lambda s: score_to_label(s, 0.05)),
        "Trained model": pd.Series(trained_model_labels(df), index=df.index),
    }


def score_all(actual, predictions):
    rows = []
    for name, guess in predictions.items():
        found = recall_score(actual, guess, labels=LABELS, average=None, zero_division=0)
        rows.append({
            "Method": name,
            "Accuracy": accuracy_score(actual, guess),
            "Macro F1": f1_score(actual, guess, average="macro", zero_division=0),
            **{f"{label} found": value for label, value in zip(LABELS, found)},
        })
    return pd.DataFrame(rows).set_index("Method")


def clean_axes(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK)


def chart_stars(df, guess, path):
    share = pd.crosstab(df["Rating"], guess, normalize="index").reindex(columns=LABELS, fill_value=0) * 100
    counts = df["Rating"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    left = pd.Series(0.0, index=share.index)
    for label in LABELS:
        ax.barh(share.index, share[label], left=left, height=0.62, color=COLORS[label],
                edgecolor="white", linewidth=2, label=label)
        for stars, value in share[label].items():
            if value >= 6:
                ax.text(left[stars] + value / 2, stars, f"{value:.0f}%", ha="center", va="center",
                        color=INK if label == "Neutral" else "white", fontsize=11)
        left += share[label]
    ax.set_yticks(share.index, [f"{s} star{'s' if s > 1 else ''}  ({counts[s]})" for s in share.index])
    ax.invert_yaxis()
    ax.set_xticks([])
    clean_axes(ax)
    worst = share.loc[1, "Neutral"]
    fig.suptitle(f"TextBlob calls {worst:.0f}% of 1-star reviews Neutral",
                 x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.875, "Label given by the original script, by star rating (number of reviews in brackets)",
             fontsize=10.5, color=MUTED)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def chart_methods(scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    panels = [("Accuracy", "All reviews labelled correctly"), ("Negative found", "Negative reviews found")]
    for ax, (column, title) in zip(axes, panels):
        values = scores[column] * 100
        ax.barh(values.index, values, height=0.58, color="#257de0")
        for i, value in enumerate(values):
            ax.text(value + 1.5, i, f"{value:.0f}%", va="center", color=INK, fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        clean_axes(ax)
    axes[0].invert_yaxis()
    fig.suptitle("The trained model finds far more unhappy customers",
                 x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def chart_mistakes(actual, predictions, path):
    names = ["TextBlob (original)", "VADER", "Trained model"]
    counts = actual.value_counts()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for ax, name in zip(axes, names):
        grid = confusion_matrix(actual, predictions[name], labels=LABELS, normalize="true") * 100
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=100)
        for row in range(3):
            for col in range(3):
                ax.text(col, row, f"{grid[row, col]:.0f}%", ha="center", va="center", fontsize=12,
                        fontweight="bold" if row == col else "normal",
                        color="white" if grid[row, col] > 64 else INK)
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), [f"{label} ({counts[label]})" for label in LABELS])
        ax.set_title(name, fontsize=12, color=INK)
        ax.set_xlabel("Label given", color=MUTED)
        clean_axes(ax)
    axes[0].set_ylabel("Label from stars", color=MUTED)
    fig.suptitle("Where each method goes wrong (bold = correct, each row adds to 100%)",
                 x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    df, total = load_reviews()
    print(f"{total} rows, {len(df)} left after removing repeats")
    predictions = label_all(df)
    scores = score_all(df["Actual"], predictions)
    print((scores * 100).round(1).to_string())

    charts, results = ROOT / "charts", ROOT / "results"
    charts.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    scores.round(4).to_csv(results / "scores.csv")
    chart_stars(df, predictions["TextBlob (original)"], charts / "textblob_by_stars.png")
    chart_methods(scores, charts / "method_comparison.png")
    chart_mistakes(df["Actual"], predictions, charts / "mistakes.png")


if __name__ == "__main__":
    main()
