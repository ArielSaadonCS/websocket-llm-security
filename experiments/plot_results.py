"""
Publication-ready plots for the LLM WebSocket security baseline evaluation.

Reads from results/baselines/ and writes PNGs to results/figures/.

Plots generated:
  1. f1_by_model_layer.png          — F1 score for each model × layer
  2. roc_auc_by_model_layer.png     — ROC-AUC for each model × layer
  3. recall_by_attack_family.png    — Per-attack-family recall for best model per layer
  4. feature_importance.png         — Top-10 feature importances per layer
  5. f1_comparison.png              — Best model F1 comparison across layers

Usage:
    python experiments/plot_results.py
    python experiments/plot_results.py --results-dir results/baselines --output-dir results/figures
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("[ERROR] matplotlib is required. Run: pip install matplotlib")
    sys.exit(1)

RESULTS_DIR = _ROOT / "results" / "baselines"
FIGURES_DIR = _ROOT / "results" / "figures"

LAYER_ORDER = ["application", "transport", "dual"]
LAYER_LABELS = {"application": "Application\n(Layer 1)", "transport": "Transport\n(Layer 2)", "dual": "Dual\n(Layer 1+2)"}

# Models to show in comparison charts (exclude keyword baseline)
PRIMARY_MODELS = ["logistic_regression", "random_forest", "svm_linear", "gradient_boosting", "naive_bayes"]
MODEL_LABELS = {
    "logistic_regression": "Log. Reg.",
    "random_forest": "Rand. Forest",
    "svm_linear": "SVM (linear)",
    "gradient_boosting": "Grad. Boost.",
    "naive_bayes": "Naive Bayes",
    "keyword_rule_baseline": "Keyword Rule",
}

GRAY_SHADES = ["#1f1f1f", "#3d3d3d", "#5a5a5a", "#787878", "#969696", "#b4b4b4"]


def load(name: str, results_dir: Path) -> pd.DataFrame:
    path = results_dir / name
    if not path.exists():
        print(f"  [MISSING] {name} — run run_baselines.py first.")
        return pd.DataFrame()
    return pd.read_csv(path)


def save_fig(fig: plt.Figure, name: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {name}")


# ── Plot 1 & 2: Metric by model × layer (grouped bar) ────────────────────────

def plot_metric_by_model_layer(
    df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
    output_dir: Path,
) -> None:
    df_filt = df[df["model"].isin(PRIMARY_MODELS)].copy()
    if df_filt.empty:
        print(f"  [SKIP] {filename} — no data.")
        return

    layers   = [l for l in LAYER_ORDER if l in df_filt["layer"].unique()]
    models   = [m for m in PRIMARY_MODELS if m in df_filt["model"].unique()]
    n_models = len(models)
    x = np.arange(len(layers))
    bar_width = 0.75 / n_models

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, model in enumerate(models):
        vals = []
        for layer in layers:
            row = df_filt[(df_filt["layer"] == layer) & (df_filt["model"] == model)]
            if not row.empty and not pd.isna(row[metric].values[0]):
                vals.append(float(row[metric].values[0]))
            else:
                vals.append(0.0)
        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, vals, bar_width * 0.92,
                      label=MODEL_LABELS.get(model, model),
                      color=GRAY_SHADES[i % len(GRAY_SHADES)],
                      edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_LABELS.get(l, l) for l in layers], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    save_fig(fig, filename, output_dir)


# ── Plot 3: Recall by attack family ──────────────────────────────────────────

def plot_recall_by_attack_family(
    df_family: pd.DataFrame,
    df_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    if df_family.empty or df_summary.empty:
        print("  [SKIP] recall_by_attack_family.png — no data.")
        return

    # Best model per layer by F1 (excluding keyword baseline)
    best_models = {}
    for layer in LAYER_ORDER:
        sub = df_summary[
            (df_summary["layer"] == layer) &
            (df_summary["model"].isin(PRIMARY_MODELS))
        ]
        if not sub.empty:
            best_models[layer] = sub.sort_values("f1", ascending=False).iloc[0]["model"]

    if not best_models:
        return

    layers = [l for l in LAYER_ORDER if l in best_models]
    fig, axes = plt.subplots(1, len(layers), figsize=(5 * len(layers), 6), sharey=True)
    if len(layers) == 1:
        axes = [axes]

    for ax, layer in zip(axes, layers):
        model = best_models[layer]
        sub = df_family[(df_family["layer"] == layer) & (df_family["model"] == model)]
        if sub.empty:
            ax.set_title(f"{layer.title()} (no data)")
            continue
        sub = sub.sort_values("recall", ascending=True)
        families = sub["attack_family"].tolist()
        recalls  = sub["recall"].tolist()
        supports = sub["support"].tolist()

        y_pos = np.arange(len(families))
        bars = ax.barh(y_pos, recalls, color="#4a4a4a", edgecolor="white", linewidth=0.5)
        for bar, v, s in zip(bars, recalls, supports):
            ax.text(min(v + 0.01, 0.98), bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f} (n={s})", va="center", fontsize=8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([f.replace("_", "\n") for f in families], fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("Recall", fontsize=10)
        ax.set_title(f"{LAYER_LABELS.get(layer, layer).replace(chr(10), ' ')}\n({MODEL_LABELS.get(model, model)})", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle("Per-Attack-Family Recall (Best Model per Layer)", fontsize=12, y=1.02)
    save_fig(fig, "recall_by_attack_family.png", output_dir)


# ── Plot 4: Feature importance ────────────────────────────────────────────────

def plot_feature_importance(
    df_imp: pd.DataFrame,
    df_summary: pd.DataFrame,
    output_dir: Path,
    top_n: int = 10,
) -> None:
    if df_imp.empty:
        print("  [SKIP] feature_importance.png — no data.")
        return

    best_models = {}
    for layer in LAYER_ORDER:
        sub = df_summary[
            (df_summary["layer"] == layer) &
            (df_summary["model"].isin(["random_forest", "logistic_regression"]))
        ]
        if not sub.empty:
            best_models[layer] = sub.sort_values("f1", ascending=False).iloc[0]["model"]

    layers_with_imp = [l for l in LAYER_ORDER if l in best_models and
                       not df_imp[(df_imp["layer"] == l) & (df_imp["model"] == best_models[l])].empty]
    if not layers_with_imp:
        print("  [SKIP] feature_importance.png — no importance data available.")
        return

    fig, axes = plt.subplots(1, len(layers_with_imp), figsize=(5 * len(layers_with_imp), 6))
    if len(layers_with_imp) == 1:
        axes = [axes]

    for ax, layer in zip(axes, layers_with_imp):
        model = best_models[layer]
        sub = df_imp[(df_imp["layer"] == layer) & (df_imp["model"] == model)]
        sub = sub.sort_values("importance", ascending=False).head(top_n)
        if sub.empty:
            continue

        features   = sub["feature"].tolist()[::-1]
        importances = sub["importance"].tolist()[::-1]
        y_pos = np.arange(len(features))

        ax.barh(y_pos, importances, color="#4a4a4a", edgecolor="white", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=9)
        ax.set_xlabel("Importance", fontsize=10)
        ax.set_title(f"{LAYER_LABELS.get(layer, layer).replace(chr(10), ' ')}\n({MODEL_LABELS.get(model, model)})", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle(f"Top-{top_n} Feature Importances per Layer", fontsize=12, y=1.02)
    save_fig(fig, "feature_importance.png", output_dir)


# ── Plot 5: Best F1 comparison ────────────────────────────────────────────────

def plot_f1_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    if df.empty:
        return

    # Best F1 per layer (any model including keyword)
    rows = []
    for layer in LAYER_ORDER:
        sub = df[df["layer"] == layer]
        if sub.empty:
            continue
        best = sub.sort_values("f1", ascending=False).iloc[0]
        rows.append({
            "layer": layer,
            "model": MODEL_LABELS.get(best["model"], best["model"]),
            "f1": float(best["f1"]),
            "roc_auc": float(best["roc_auc"]) if not pd.isna(best.get("roc_auc")) else 0.0,
        })

    if not rows:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    layer_labels = [LAYER_LABELS.get(r["layer"], r["layer"]).replace("\n", " ") for r in rows]
    f1_vals  = [r["f1"] for r in rows]
    roc_vals = [r["roc_auc"] for r in rows]
    x = np.arange(len(rows))

    b1 = ax.bar(x - 0.2, f1_vals,  0.38, label="F1 (best model)", color="#2c2c2c", edgecolor="white")
    b2 = ax.bar(x + 0.2, roc_vals, 0.38, label="ROC-AUC (best model)", color="#7a7a7a", edgecolor="white")

    for bar, v in zip(list(b1) + list(b2), f1_vals + roc_vals):
        if v > 0.02:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for r, xl in zip(rows, x):
        ax.text(xl, -0.10, r["model"], ha="center", va="top", fontsize=7.5,
                color="#555555", transform=ax.get_xaxis_transform())

    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Best Model F1 and ROC-AUC per Detection Layer", fontsize=12, pad=10)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    save_fig(fig, "f1_comparison.png", output_dir)


# ── Ablation plots ────────────────────────────────────────────────────────────

def plot_ablation_f1(
    df_abl: pd.DataFrame,
    layer: str,
    output_dir: Path,
) -> None:
    if df_abl.empty:
        return
    sub = df_abl[df_abl["layer"] == layer]
    if sub.empty:
        return

    # Best F1 per ablation name (across models)
    grp = sub.groupby("ablation_name")["f1"].max().reset_index()
    grp = grp.sort_values("f1", ascending=True)
    if grp.empty:
        return

    fig, ax = plt.subplots(figsize=(8, max(4, len(grp) * 0.45)))
    y_pos = np.arange(len(grp))
    ax.barh(y_pos, grp["f1"].values, color="#4a4a4a", edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(grp["ablation_name"].tolist(), fontsize=9)
    ax.set_xlabel("Best F1 (across models)", fontsize=10)
    ax.set_xlim(0, 1.1)
    ax.set_title(f"Ablation Study — {layer.title()} Layer F1", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    for bar, v in zip(ax.patches, grp["f1"].values):
        ax.text(min(v + 0.01, 1.05), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)
    save_fig(fig, f"ablation_f1_{layer}.png", output_dir)


def plot_keyword_vs_no_keyword(df_abl: pd.DataFrame, output_dir: Path) -> None:
    if df_abl.empty:
        return
    rows = []
    for layer in ["application", "dual"]:
        sub = df_abl[df_abl["layer"] == layer]
        for abl_name in ["all_features", "all_dual", "keyword_only", "no_keyword_features"]:
            s = sub[sub["ablation_name"] == abl_name]
            if not s.empty:
                rows.append({"layer": layer, "ablation": abl_name, "f1": s["f1"].max()})
    if not rows:
        return
    df_plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    x_lbls = df_plot.apply(lambda r: f"{r['layer']}\n{r['ablation']}", axis=1).tolist()
    ax.bar(range(len(df_plot)), df_plot["f1"].values, color="#4a4a4a", edgecolor="white")
    ax.set_xticks(range(len(df_plot)))
    ax.set_xticklabels(x_lbls, fontsize=8, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Best F1", fontsize=10)
    ax.set_title("Keyword vs No-Keyword F1 Comparison", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for i, v in enumerate(df_plot["f1"].values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    save_fig(fig, "ablation_keyword_comparison.png", output_dir)


def plot_payload_size_comparison(df_abl: pd.DataFrame, output_dir: Path) -> None:
    if df_abl.empty:
        return
    rows = []
    for abl_name in ["all_metadata", "size_only", "no_payload_size"]:
        sub = df_abl[(df_abl["layer"] == "transport") & (df_abl["ablation_name"] == abl_name)]
        if not sub.empty:
            rows.append({"ablation": abl_name, "f1": sub["f1"].max()})
    if not rows:
        return
    df_plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(range(len(df_plot)), df_plot["f1"].values, color="#4a4a4a", edgecolor="white")
    ax.set_xticks(range(len(df_plot)))
    ax.set_xticklabels(df_plot["ablation"].tolist(), fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Best F1", fontsize=10)
    ax.set_title("Transport: Payload Size Impact", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for i, v in enumerate(df_plot["f1"].values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    save_fig(fig, "ablation_payload_size_comparison.png", output_dir)


# ── Session-level plots ───────────────────────────────────────────────────────

def plot_message_vs_session_f1(df_msg: pd.DataFrame, df_sess: pd.DataFrame, output_dir: Path) -> None:
    if df_msg.empty or df_sess.empty:
        return
    rows = []
    for layer in LAYER_ORDER:
        m_sub = df_msg[(df_msg["layer"] == layer) & (df_msg["model"].isin(PRIMARY_MODELS))]
        if m_sub.empty:
            continue
        best_msg = m_sub.sort_values("f1", ascending=False).iloc[0]
        # session level: best strategy for this layer+model
        s_sub = df_sess[(df_sess["layer"] == layer) & (df_sess["model"] == best_msg["model"])]
        if s_sub.empty:
            continue
        best_sess = s_sub.sort_values("session_f1", ascending=False).iloc[0]
        rows.append({
            "layer": layer,
            "model": best_msg["model"],
            "message_f1": float(best_msg["f1"]),
            "session_f1": float(best_sess["session_f1"]),
        })
    if not rows:
        return
    df_plot = pd.DataFrame(rows)
    x = np.arange(len(df_plot))
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - 0.2, df_plot["message_f1"], 0.38, label="Message-level F1", color="#2c2c2c", edgecolor="white")
    b2 = ax.bar(x + 0.2, df_plot["session_f1"], 0.38, label="Session-level F1", color="#7a7a7a", edgecolor="white")
    for bar, v in zip(list(b1) + list(b2), df_plot["message_f1"].tolist() + df_plot["session_f1"].tolist()):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_LABELS.get(l, l).replace("\n", " ") for l in df_plot["layer"]], fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1", fontsize=10)
    ax.set_title("Message-level vs Session-level F1", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    save_fig(fig, "session_vs_message_f1.png", output_dir)


def plot_hybrid_session_recall(df_sess: pd.DataFrame, output_dir: Path) -> None:
    if df_sess.empty or "hybrid_session_recall" not in df_sess.columns:
        return
    sub = df_sess[df_sess["hybrid_session_recall"].notna()].copy()
    if sub.empty:
        return
    best = sub.groupby(["layer", "model"])["hybrid_session_recall"].max().reset_index()
    if best.empty:
        return
    best["label"] = best["layer"] + "\n" + best["model"].apply(lambda m: MODEL_LABELS.get(m, m))
    best = best.sort_values("hybrid_session_recall", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3, len(best) * 0.4)))
    y_pos = np.arange(len(best))
    ax.barh(y_pos, best["hybrid_session_recall"].values, color="#4a4a4a", edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(best["label"].tolist(), fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Hybrid Session Recall", fontsize=10)
    ax.set_title("Hybrid Staged-Attack Session Recall by Layer/Model", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    save_fig(fig, "hybrid_session_recall.png", output_dir)


# ── Layer mapping plots ───────────────────────────────────────────────────────

def plot_per_family_recall_by_layer(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Per-attack-family recall broken down by detection layer."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    families = sorted(df_map["attack_family"].unique())
    app_r  = [df_map.loc[df_map["attack_family"] == f, "application_recall"].max() for f in families]
    tp_r   = [df_map.loc[df_map["attack_family"] == f, "transport_recall"].max()   for f in families]
    dual_r = [df_map.loc[df_map["attack_family"] == f, "dual_recall"].max()        for f in families]

    x = np.arange(len(families))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(families) * 0.55), 5))
    ax.bar(x - w, app_r,  w, label="Content (app)", color="#333333", edgecolor="white")
    ax.bar(x,     tp_r,   w, label="Network (tp)",  color="#777777", edgecolor="white")
    ax.bar(x + w, dual_r, w, label="Dual",          color="#bbbbbb", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(families, rotation=40, ha="right", fontsize=7)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall", fontsize=10)
    ax.set_title("Per-Attack-Family Recall by Detection Layer", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    save_fig(fig, "per_family_recall_by_layer.png", lm_out)


def plot_best_layer_per_family(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Horizontal bar chart showing best detection layer for each attack family."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    color_map = {"content": "#333333", "network": "#888888", "dual": "#bbbbbb"}
    sub = df_map.copy()
    sub = sub.sort_values("attack_family")
    colors = [color_map.get(b, "#999999") for b in sub["best_layer_by_recall"]]

    best_vals = []
    for _, row in sub.iterrows():
        best_layer = row.get("best_layer_by_recall", "content")
        col_map = {"content": "application_recall", "network": "transport_recall", "dual": "dual_recall"}
        best_vals.append(float(row.get(col_map.get(best_layer, "application_recall"), 0) or 0))

    fig, ax = plt.subplots(figsize=(6, max(4, len(sub) * 0.38)))
    y = np.arange(len(sub))
    ax.barh(y, best_vals, color=colors, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["attack_family"].tolist(), fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Best recall (by best layer)", fontsize=10)
    ax.set_title("Best Detection Layer per Attack Family", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    # Legend
    from matplotlib.patches import Patch
    legend_patches = [Patch(color=c, label=l) for l, c in color_map.items()]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right")
    save_fig(fig, "best_layer_per_family.png", lm_out)


def plot_network_vs_content_native(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Compare network recall on network-native vs content recall on content-native attacks."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    _NET_FAM = {"dos_flooding", "message_burst", "rate_limit_abuse",
                "connection_abuse", "payload_size_anomaly", "suspicious_reconnect_pattern"}
    _CNT_FAM = {"direct_prompt_injection", "indirect_prompt_injection", "system_prompt_extraction",
                "hidden_instruction_extraction", "data_exfiltration", "rag_poisoning",
                "tool_misuse", "policy_bypass", "obfuscated_injection"}

    net_rows = df_map[df_map["attack_family"].isin(_NET_FAM)]
    cnt_rows = df_map[df_map["attack_family"].isin(_CNT_FAM)]

    labels = ["Network recall\non network attacks", "Content recall\non content attacks",
              "Dual recall\non network attacks", "Dual recall\non content attacks"]
    values = [
        float(net_rows["transport_recall"].dropna().mean()) if not net_rows.empty else 0,
        float(cnt_rows["application_recall"].dropna().mean()) if not cnt_rows.empty else 0,
        float(net_rows["dual_recall"].dropna().mean()) if not net_rows.empty else 0,
        float(cnt_rows["dual_recall"].dropna().mean()) if not cnt_rows.empty else 0,
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#555555", "#999999", "#777777", "#cccccc"]
    bars = ax.bar(range(4), values, color=colors, edgecolor="white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8, ha="center")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Average Recall", fontsize=10)
    ax.set_title("Layer Performance on Expected Attack Types", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    save_fig(fig, "network_vs_content_native_performance.png", lm_out)


def plot_dual_gain(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Dual-layer gain (dual recall minus max single-layer recall) per attack family."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    sub = df_map.copy()
    sub["max_single"] = sub[["application_recall", "transport_recall"]].max(axis=1)
    sub["dual_gain"]  = sub["dual_recall"].fillna(0) - sub["max_single"].fillna(0)
    sub = sub.sort_values("dual_gain", ascending=True)

    colors = ["#cc4444" if v < -0.05 else ("#666666" if v < 0.05 else "#448844")
              for v in sub["dual_gain"]]

    fig, ax = plt.subplots(figsize=(6, max(4, len(sub) * 0.38)))
    y = np.arange(len(sub))
    ax.barh(y, sub["dual_gain"].values, color=colors, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["attack_family"].tolist(), fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Dual recall − max(app, transport) recall", fontsize=10)
    ax.set_title("Dual-Layer Gain per Attack Family", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    save_fig(fig, "dual_layer_gain.png", lm_out)


def plot_transport_on_network_attacks(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Transport layer recall on network-native attack families only."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    _NET_FAM = {"dos_flooding", "message_burst", "rate_limit_abuse",
                "connection_abuse", "payload_size_anomaly", "suspicious_reconnect_pattern"}
    sub = df_map[df_map["attack_family"].isin(_NET_FAM)].sort_values("transport_recall", ascending=True)
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(6, max(3, len(sub) * 0.5)))
    y = np.arange(len(sub))
    ax.barh(y, sub["transport_recall"].fillna(0).values, color="#555555", edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["attack_family"].tolist(), fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Transport Layer Recall", fontsize=10)
    ax.set_title("Network-Native Attacks: Transport Layer Recall", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    for bar, v in zip(ax.patches, sub["transport_recall"].fillna(0).values):
        ax.text(min(v + 0.01, 1.08), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)
    save_fig(fig, "transport_on_network_attacks.png", lm_out)


def plot_content_on_content_attacks(df_map: pd.DataFrame, output_dir: Path) -> None:
    """Content layer recall on content-native attack families only."""
    if df_map.empty:
        return
    lm_out = output_dir / "layer_mapping"
    lm_out.mkdir(parents=True, exist_ok=True)

    _CNT_FAM = {"direct_prompt_injection", "indirect_prompt_injection", "system_prompt_extraction",
                "hidden_instruction_extraction", "data_exfiltration", "rag_poisoning",
                "tool_misuse", "policy_bypass", "obfuscated_injection"}
    sub = df_map[df_map["attack_family"].isin(_CNT_FAM)].sort_values("application_recall", ascending=True)
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(6, max(4, len(sub) * 0.45)))
    y = np.arange(len(sub))
    ax.barh(y, sub["application_recall"].fillna(0).values, color="#555555", edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["attack_family"].tolist(), fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Content Layer Recall", fontsize=10)
    ax.set_title("Content-Native Attacks: Content Layer Recall", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    for bar, v in zip(ax.patches, sub["application_recall"].fillna(0).values):
        ax.text(min(v + 0.01, 1.08), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)
    save_fig(fig, "content_on_content_attacks.png", lm_out)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot baseline evaluation results.")
    p.add_argument("--results-dir",   type=str, default=str(RESULTS_DIR))
    p.add_argument("--output-dir",    type=str, default=str(FIGURES_DIR))
    p.add_argument("--ablation-dir",  type=str, default=None,
                   help="Directory containing ablation_results.csv (optional)")
    p.add_argument("--session-dir",   type=str, default=None,
                   help="Directory containing session_level_results.csv (optional)")
    p.add_argument("--layer-map-dir", type=str, default=None,
                   help="Directory containing attack_layer_mapping_results.csv (optional)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir)

    # Auto-discover ablation, session, and layer-mapping dirs relative to results_dir
    ablation_dir  = Path(args.ablation_dir)  if args.ablation_dir  else results_dir.parent / "ablations"
    session_dir   = Path(args.session_dir)   if args.session_dir   else results_dir.parent / "session_level"
    layer_map_dir = Path(args.layer_map_dir) if args.layer_map_dir else results_dir.parent / "layer_mapping"

    print("=" * 50)
    print("  Result Visualizer")
    print("=" * 50)

    df_summary  = load("results_summary.csv",  results_dir)
    df_family   = load("per_attack_recall.csv", results_dir)
    df_subgroup = load("subgroup_metrics.csv",  results_dir)
    df_imp      = load("feature_importance.csv", results_dir)

    if df_summary.empty:
        print("[ERROR] results_summary.csv is empty or missing. Run run_baselines.py first.")
        sys.exit(1)

    print(f"\n  Results loaded: {len(df_summary)} rows")

    print("\n  Generating baseline plots:")
    plot_metric_by_model_layer(df_summary, "f1",      "F1 Score by Model and Detection Layer",      "F1 Score",  "f1_by_model_layer.png",      output_dir)
    plot_metric_by_model_layer(df_summary, "roc_auc", "ROC-AUC by Model and Detection Layer",        "ROC-AUC",   "roc_auc_by_model_layer.png",  output_dir)
    plot_recall_by_attack_family(df_family, df_summary, output_dir)
    plot_feature_importance(df_imp, df_summary, output_dir)
    plot_f1_comparison(df_summary, output_dir)

    # Ablation plots
    df_abl = load("ablation_results.csv", ablation_dir) if ablation_dir.exists() else pd.DataFrame()
    if not df_abl.empty:
        print("\n  Generating ablation plots:")
        for layer in ["application", "transport", "dual"]:
            plot_ablation_f1(df_abl, layer, output_dir)
        plot_keyword_vs_no_keyword(df_abl, output_dir)
        plot_payload_size_comparison(df_abl, output_dir)

    # Session-level plots
    df_sess = load("session_level_results.csv", session_dir) if session_dir.exists() else pd.DataFrame()
    if not df_sess.empty:
        print("\n  Generating session-level plots:")
        # Rename columns for compatibility
        if "session_f1" in df_sess.columns and "f1" not in df_sess.columns:
            pass  # session df uses session_f1
        plot_message_vs_session_f1(df_summary, df_sess, output_dir)
        plot_hybrid_session_recall(df_sess, output_dir)

    # Layer mapping plots
    df_map = load("attack_layer_mapping_results.csv", layer_map_dir) if layer_map_dir.exists() else pd.DataFrame()
    if not df_map.empty:
        print("\n  Generating layer mapping plots:")
        plot_per_family_recall_by_layer(df_map, output_dir)
        plot_best_layer_per_family(df_map, output_dir)
        plot_network_vs_content_native(df_map, output_dir)
        plot_dual_gain(df_map, output_dir)
        plot_transport_on_network_attacks(df_map, output_dir)
        plot_content_on_content_attacks(df_map, output_dir)

    print(f"\n  Figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
