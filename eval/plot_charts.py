"""Generate 300-DPI evaluation charts for the report and presentation slides."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "eval" / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def plot_triage_domain_shift(df_triage: pd.DataFrame) -> Path:
    models = df_triage["model"].tolist()
    f1_trans = (df_triage["f1_translated"] * 100).tolist()
    f1_cas = (df_triage["f1_casual"] * 100).tolist()

    x = np.arange(len(models))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - w / 2, f1_trans, w, label="Test Translated (Formal, n=350)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, f1_cas, w, label="Test Casual (Santai, n=71)", color="#d97724")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Perbandingan Macro-F1 Klasifikasi Intent: Data Formal vs Bahasa Santai", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2)
    fig.tight_layout()
    out = FIG_DIR / "01_triage_domain_shift.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_peft_efficiency(df_triage: pd.DataFrame) -> Path:
    sub = df_triage[df_triage["model"].str.contains("IndoBERT")].copy()
    labels = sub["model"].tolist()
    sizes = sub["size_mb"].tolist()
    params_pct = [round(p / 124449034 * 100, 2) for p in sub["trainable_params"].tolist()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8))
    colors = ["#2b5c8f", "#2e8b57"]

    bars1 = ax1.bar(labels, sizes, color=colors, width=0.5)
    for b, val in zip(bars1, sizes):
        ax1.annotate(f"{val:.2f} MB", (b.get_x() + b.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold")
    ax1.set_title("Ukuran Model Tersimpan (MB)")
    ax1.set_ylabel("Megabyte (MB)")
    ax1.set_ylim(0, max(sizes) * 1.2)

    bars2 = ax2.bar(labels, params_pct, color=colors, width=0.5)
    for b, val in zip(bars2, params_pct):
        ax2.annotate(f"{val:.2f}%", (b.get_x() + b.get_width() / 2, val), xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold")
    ax2.set_title("Persentase Parameter Dilatih (%)")
    ax2.set_ylabel("Persentase (%)")
    ax2.set_ylim(0, 120)

    fig.suptitle("Efisiensi PEFT LoRA vs Full Fine-Tuning pada IndoBERT", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "02_peft_efficiency.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_system_comparison(summary: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.0))

    # Left: Quality & operational metrics (%)
    metrics = ["Skor Judge\n(skala %)", "Lolos Regex\nJebakan", "Akurasi Tool\n(Aksi DB)"]
    base_vals = [summary["base_judge_avg"] / 5 * 100, summary["base_rule_sop_pass_traps"] * 100, 0.0]
    ma_vals = [summary["ma_judge_avg"] / 5 * 100, summary["ma_rule_sop_pass_traps"] * 100, summary["ma_tool_acc"] * 100]

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w / 2, base_vals, w, label="Single-Prompt Baseline", color="#7a8b99")
    b2 = ax1.bar(x + w / 2, ma_vals, w, label="Multi-Agent System", color="#2b5c8f")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            lbl = "N/A" if h == 0 else f"{h:.1f}%"
            ax1.annotate(lbl, (b.get_x() + b.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylabel("Skor / Akurasi (%)")
    ax1.set_ylim(0, 122)
    ax1.set_title("Performa Fungsional (25 Tiket)", pad=22)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.5)

    # Right: API call cost trade-off
    systems = ["Single-Prompt\nBaseline", "Multi-Agent\nSystem"]
    calls = [summary["avg_base_api_calls"], summary["avg_ma_api_calls"]]
    bars_c = ax2.bar(systems, calls, color=["#7a8b99", "#d97724"], width=0.45)
    for b, v in zip(bars_c, calls):
        ax2.annotate(f"{v:.2f}x", (b.get_x() + b.get_width() / 2, v), xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold")
    ax2.set_ylabel("Rata-rata API Call / Tiket")
    ax2.set_ylim(0, max(calls) * 1.25)
    ax2.set_title("Trade-off Biaya Panggilan API")

    fig.suptitle("Perbandingan Single-Prompt Baseline vs Multi-Agent System", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "03_system_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    df_triage = pd.read_csv(RESULTS_DIR / "triage_comparison.csv")
    summary = json.loads((RESULTS_DIR / "eval_summary.json").read_text(encoding="utf-8"))
    p1 = plot_triage_domain_shift(df_triage)
    p2 = plot_peft_efficiency(df_triage)
    p3 = plot_system_comparison(summary)
    print("Generated charts:", p1.name, p2.name, p3.name)


if __name__ == "__main__":
    main()
