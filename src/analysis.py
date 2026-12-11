"""Comparative analysis and plots built on the saved sentence-level scores."""
from typing import Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # no display needed; Streamlit/CLI just save or show the figure
import matplotlib.pyplot as plt

from src.evaluation import METRIC_COLS

COLORS = {"traditional": "#2b6cb0", "llm": "#dd6b20"}


def _metrics_present(df: pd.DataFrame) -> List[str]:
    return [m for m in METRIC_COLS if m in df and df[m].notna().any()]


def attach_features(sentence_scores: pd.DataFrame, translations: pd.DataFrame) -> pd.DataFrame:
    cols = ["id", "category", "n_tokens", "parse_depth", "n_clauses", "length_bucket"]
    return sentence_scores.merge(translations[cols], on="id", how="left")


def group_table(scores: pd.DataFrame, by: str, metric: str = "chrF") -> pd.DataFrame:
    """Mean metric per group (length bucket, category, ...) per system, plus counts."""
    pivot = scores.pivot_table(index=by, columns="system", values=metric, aggfunc="mean").round(2)
    pivot["n_sentences"] = scores.groupby(by)["id"].nunique()
    return pivot


def paired_bootstrap(scores: pd.DataFrame, metric: str, sys_a: str, sys_b: str,
                     n_resamples: int = 2000, seed: int = 42) -> Dict:
    """Paired bootstrap on sentence-level scores: how often is A better than B when
    the test set is resampled? Small test sets => wide intervals; report them."""
    a = scores[scores.system == sys_a].set_index("id")[metric]
    b = scores[scores.system == sys_b].set_index("id")[metric]
    ids = a.index.intersection(b.index)
    diff = (a.loc[ids] - b.loc[ids]).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                      for _ in range(n_resamples)])
    return {
        "metric": metric, "mean_difference": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "p_a_not_better": float((means <= 0).mean()),
        "a_wins": int((diff > 0).sum()), "b_wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()), "n": int(len(diff)),
    }


def metric_correlation(scores: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between metrics across all sentence-level scores."""
    return scores[_metrics_present(scores)].corr(method="spearman").round(2)


def biggest_gaps(scores: pd.DataFrame, translations: pd.DataFrame, sys_a: str, sys_b: str,
                     metric: str = "chrF", k: int = 5) -> pd.DataFrame:
    """Sentences where the two systems differ most (use these for error analysis)."""
    a = scores[scores.system == sys_a].set_index("id")[metric]
    b = scores[scores.system == sys_b].set_index("id")[metric]
    gap = (a - b).dropna().rename("gap").to_frame()
    gap["abs"] = gap["gap"].abs()
    top = gap.sort_values("abs", ascending=False).head(k).drop(columns="abs").reset_index()
    cols = ["id", "source", "reference"] + [c for c in translations.columns if c.startswith("hyp_")]
    return top.merge(translations[cols], on="id").round(2)


# ----------------------------------------------------------------------- plots
def plot_corpus_metrics(summary: Dict):
    names = {k: v["name"] for k, v in summary["systems"].items()}
    metrics = [m for m in METRIC_COLS
               if any(summary["corpus_scores"][k].get(m) is not None for k in names)]
    x, width = np.arange(len(metrics)), 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (key, label) in enumerate(names.items()):
        vals = [summary["corpus_scores"][key].get(m) or 0 for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=label, color=COLORS.get(key))
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (0-100)")
    ax.set_title("Corpus-level translation quality")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_group(scores: pd.DataFrame, by: str, metric: str = "chrF"):
    table = group_table(scores, by, metric).drop(columns="n_sentences")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    table.plot(kind="bar", ax=ax, color=[COLORS.get(c) for c in table.columns], rot=20)
    ax.set_ylabel(f"Mean sentence {metric}")
    ax.set_title(f"{metric} by {by.replace('_', ' ')}")
    fig.tight_layout()
    return fig


def plot_pos_distribution(counts: Dict[str, int]):
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([k for k, _ in items], [v for _, v in items], color="#2f855a")
    ax.set_title("POS tag distribution of source sentences")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_latency(summary: Dict):
    names = {k: v["name"] for k, v in summary["systems"].items()}
    vals = [summary["systems"][k].get("mean_latency_s") or 0 for k in names]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(list(names.values()), vals, color=[COLORS.get(k) for k in names])
    ax.bar_label(bars, fmt="%.2f s", fontsize=8)
    ax.set_ylabel("Mean seconds per sentence")
    ax.set_title("Translation latency")
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout()
    return fig


def save_all_figures(result: Dict, out_dir) -> List[str]:
    """Write every figure used in the report to out_dir; returns the file names."""
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = attach_features(result["sentence_scores"], result["translations"])
    made = []
    for fname, fig in [("corpus_metrics.png", plot_corpus_metrics(result["summary"])),
                       ("chrf_by_length.png", plot_group(scores, "length_bucket")),
                       ("chrf_by_category.png", plot_group(scores, "category")),
                       ("latency.png", plot_latency(result["summary"]))]:
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
        made.append(fname)
    return made
