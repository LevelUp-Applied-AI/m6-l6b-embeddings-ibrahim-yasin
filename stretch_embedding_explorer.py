import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel
import torch


OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


# ----------------------------------------------------------------
# 1. Load GloVe vectors
# ----------------------------------------------------------------
def load_glove(path, selected_words):
    embeddings = {}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]

            if word in selected_words:
                embeddings[word] = np.array(parts[1:], dtype=float)

            if len(embeddings) == len(selected_words):
                break

    return embeddings


word_categories = {
    "countries": [
        "jordan", "egypt", "france", "germany", "china", "india", "brazil",
        "canada", "italy", "spain", "turkey", "japan", "mexico", "russia",
        "america", "iraq", "syria", "lebanon", "qatar", "kuwait",
        "morocco", "tunisia", "algeria", "pakistan", "iran", "norway",
        "sweden", "denmark", "poland", "greece", "portugal", "ireland",
        "australia", "korea", "thailand", "malaysia", "indonesia", "argentina",
        "chile", "peru"
    ],
    "sports": [
        "football", "basketball", "tennis", "golf", "cricket", "baseball",
        "soccer", "volleyball", "boxing", "swimming", "running", "cycling",
        "coach", "player", "team", "match", "league", "goal", "stadium",
        "tournament", "champion", "score", "race", "athlete", "training",
        "referee", "defense", "offense", "medal", "winner", "fitness",
        "game", "season", "club", "fans", "competition", "injury", "win",
        "loss", "final"
    ],
    "business": [
        "market", "stock", "money", "bank", "finance", "investment",
        "company", "profit", "loss", "trade", "sales", "revenue",
        "customer", "product", "price", "growth", "economy", "business",
        "budget", "income", "tax", "loan", "debt", "capital", "cost",
        "cash", "credit", "shares", "investor", "startup", "industry",
        "retail", "demand", "supply", "inflation", "salary", "earnings",
        "contract", "deal", "risk"
    ],
    "technology": [
        "computer", "software", "hardware", "internet", "data", "network",
        "algorithm", "python", "java", "database", "server", "cloud",
        "robot", "machine", "learning", "model", "code", "program",
        "application", "website", "digital", "security", "encryption",
        "device", "mobile", "screen", "keyboard", "processor", "memory",
        "system", "platform", "technology", "email", "browser", "search",
        "engine", "sensor", "automation", "virtual", "online"
    ],
    "emotions": [
        "happy", "sad", "angry", "fear", "love", "hate", "joy",
        "pain", "excited", "nervous", "calm", "proud", "shame",
        "guilt", "hope", "worry", "stress", "peace", "lonely",
        "brave", "confident", "anxious", "relaxed", "surprised",
        "bored", "tired", "upset", "afraid", "kind", "jealous",
        "grateful", "trust", "doubt", "curious", "patient", "mad",
        "glad", "sorry", "hurt", "secure"
    ],
}

selected_words = [word for words in word_categories.values() for word in words]

# Words to annotate in the word panel — chosen to be recognisable landmarks
# across all five categories; keep the list short to avoid clutter.
_NOTABLE_WORDS = [
    "jordan", "france", "football", "goal", "money",
    "market", "computer", "python", "happy", "angry"
]


# ----------------------------------------------------------------
# 2. DistilBERT mean-pooling + batch encoder
# ----------------------------------------------------------------
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)


def get_distilbert_embeddings(texts):
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()

    embeddings = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text, return_tensors="pt",
                truncation=True, padding=True, max_length=512
            )
            outputs = model(**inputs)
            embedding = mean_pooling(outputs, inputs["attention_mask"])
            embeddings.append(embedding.squeeze().numpy())

    return np.array(embeddings)


# ----------------------------------------------------------------
# 3. Shared colour-map builder
# ----------------------------------------------------------------
def _build_color_map(categories):
    """Return {category: colour} using tab10, sorted for reproducibility."""
    palette = plt.cm.tab10.colors
    return {cat: palette[i % len(palette)] for i, cat in enumerate(sorted(set(categories)))}


# ----------------------------------------------------------------
# 4. Optional cluster-boundary visualisations
# ----------------------------------------------------------------
def _draw_convex_hulls(ax, reduced, labels, color_map):
    """Fill a convex hull around each category cluster (fallback: skip if < 3 pts)."""
    for cat, color in color_map.items():
        idx = [i for i, l in enumerate(labels) if l == cat]
        pts = reduced[idx]
        if len(pts) < 3:
            continue
        try:
            hull = ConvexHull(pts)
            poly = plt.Polygon(
                pts[hull.vertices], closed=True,
                facecolor=color, alpha=0.08,
                edgecolor=color, linewidth=1.2, linestyle="--"
            )
            ax.add_patch(poly)
        except Exception:
            pass


def _draw_centroids(ax, reduced, labels, color_map):
    """Mark the geometric centroid of each cluster with an X marker."""
    for cat, color in color_map.items():
        idx = [i for i, l in enumerate(labels) if l == cat]
        if idx:
            cx, cy = reduced[idx].mean(axis=0)
            ax.scatter(
                cx, cy, marker="X", s=130, color=color,
                edgecolors="black", linewidths=0.8, zorder=5
            )


# ----------------------------------------------------------------
# 5. Data-computation layer (no plotting side effects)
# ----------------------------------------------------------------
def _compute_word_embeddings(glove_path):
    """Return (reduced_2d, words, labels) from GloVe + t-SNE.

    t-SNE is used here because GloVe vectors occupy a high-dimensional space
    with complex non-linear neighbourhood structure.  t-SNE preserves local
    geometry, making semantic clusters (countries, sports, …) visually
    separable in 2D without distorting the relative density of each group.
    """
    embeddings = load_glove(glove_path, selected_words)
    words = list(embeddings.keys())
    vectors = np.array([embeddings[w] for w in words])

    labels = []
    for word in words:
        for cat, cat_words in word_categories.items():
            if word in cat_words:
                labels.append(cat)
                break

    reducer = TSNE(
        n_components=2, perplexity=30, random_state=42,
        init="pca", learning_rate="auto"
    )
    reduced = reducer.fit_transform(vectors)
    return reduced, words, labels


def _compute_document_embeddings(csv_path):
    """Return (reduced_2d, categories, selected_articles) from DistilBERT + PCA.

    PCA is used here because DistilBERT embeddings (768-d) lie close to a
    low-rank linear subspace — the dominant variance directions capture most
    of the semantic signal.  PCA is also fully deterministic, which matters
    for reproducible portfolio outputs.
    """
    df = pd.read_csv(csv_path)
    selected_articles = (
        df.groupby("category")
        .head(4)
        .reset_index(drop=True)
        .head(20)
    )

    texts = selected_articles["text"].astype(str).tolist()
    categories = selected_articles["category"].tolist()

    embeddings = get_distilbert_embeddings(texts)
    reducer = PCA(n_components=2, random_state=42)
    reduced = reducer.fit_transform(embeddings)
    return reduced, categories, selected_articles


# ----------------------------------------------------------------
# 6. Panel renderers — accept ax for composability
# ----------------------------------------------------------------
def _render_word_panel(ax, reduced, words, labels, color_map):
    for cat in word_categories:
        idx = [i for i, l in enumerate(labels) if l == cat]
        ax.scatter(
            reduced[idx, 0], reduced[idx, 1],
            label=cat, color=color_map[cat],
            alpha=0.7, s=45, edgecolors="white", linewidths=0.3
        )

    _draw_convex_hulls(ax, reduced, labels, color_map)
    _draw_centroids(ax, reduced, labels, color_map)

    for i, word in enumerate(words):
        if word in _NOTABLE_WORDS:
            ax.annotate(
                word, (reduced[i, 0], reduced[i, 1]),
                fontsize=9, fontweight="bold",
                xytext=(4, 4), textcoords="offset points"
            )

    ax.set_title("Word Embedding Space (t-SNE)", fontweight="bold", pad=10)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="best", framealpha=0.8)
    ax.grid(True, alpha=0.2, linestyle="--")


def _render_document_panel(ax, reduced, categories, selected_articles, color_map):
    for cat in sorted(set(categories)):
        idx = [i for i, c in enumerate(categories) if c == cat]
        ax.scatter(
            reduced[idx, 0], reduced[idx, 1],
            label=cat, color=color_map[cat],
            alpha=0.7, s=60, edgecolors="white", linewidths=0.3
        )

    _draw_convex_hulls(ax, reduced, categories, color_map)
    _draw_centroids(ax, reduced, categories, color_map)

    # Annotate only the first document per category to avoid label clutter.
    annotated = set()
    for i, row in selected_articles.iterrows():
        cat = row["category"]
        if cat not in annotated:
            label = str(row["text"])[:25].rstrip() + "…"
            ax.annotate(
                label, (reduced[i, 0], reduced[i, 1]),
                fontsize=8, alpha=0.85,
                xytext=(5, 5), textcoords="offset points"
            )
            annotated.add(cat)

    ax.set_title("Document Embedding Space (PCA)", fontweight="bold", pad=10)
    ax.set_xlabel("PCA Dimension 1")
    ax.set_ylabel("PCA Dimension 2")
    ax.legend(loc="best", framealpha=0.8)
    ax.grid(True, alpha=0.2, linestyle="--")


# ----------------------------------------------------------------
# 7. Public API — original function signatures preserved
# ----------------------------------------------------------------
def plot_word_embeddings(glove_path):
    reduced, words, labels = _compute_word_embeddings(glove_path)
    color_map = _build_color_map(labels)
    fig, ax = plt.subplots(figsize=(12, 8))
    _render_word_panel(ax, reduced, words, labels, color_map)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/word_embedding_space.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_document_embeddings(csv_path):
    reduced, categories, selected_articles = _compute_document_embeddings(csv_path)
    color_map = _build_color_map(categories)
    fig, ax = plt.subplots(figsize=(12, 8))
    _render_document_panel(ax, reduced, categories, selected_articles, color_map)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/document_embedding_space.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_comparison(glove_path, bbc_path):
    """Side-by-side comparison: GloVe t-SNE (left) vs DistilBERT PCA (right)."""
    reduced_words, words, word_labels = _compute_word_embeddings(glove_path)
    reduced_docs, doc_categories, selected_articles = _compute_document_embeddings(bbc_path)

    word_colors = _build_color_map(word_labels)
    doc_colors = _build_color_map(doc_categories)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        "Embedding Space Comparison: GloVe Words vs DistilBERT Documents",
        fontsize=15, fontweight="bold"
    )

    _render_word_panel(ax_left, reduced_words, words, word_labels, word_colors)
    _render_document_panel(ax_right, reduced_docs, doc_categories, selected_articles, doc_colors)

    plt.tight_layout()
    out_path = f"{OUTPUT_DIR}/embedding_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    glove_path = "data/glove_50k_50d.txt"
    bbc_path = "data/bbc_news.csv"

    plot_comparison(glove_path, bbc_path)
    print("Saved plots to results/")
