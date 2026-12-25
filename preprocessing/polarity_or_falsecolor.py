"""
SAR Quicklook RGB Channel Diagnostic
-------------------------------------
Usage:
    python diagnose_sar_channels.py --image /path/to/image.png
    python diagnose_sar_channels.py --image /path/to/image.png --save  # also saves output figures

Determines whether the 3 RGB channels are:
  - A false-color composite (single quantity mapped through a colormap)
  - Independent polarization channels (e.g. VV, VH, VV/VH)
"""

import argparse
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


# ──────────────────────────────────────────────
# Core diagnostics
# ──────────────────────────────────────────────

def compute_correlations(r, g, b):
    """Pearson and Spearman correlations between every channel pair."""
    pairs = [("R-G", r, g), ("R-B", r, b), ("G-B", g, b)]
    results = {}
    for name, a, b_ in pairs:
        flat_a, flat_b = a.flatten().astype(float), b_.flatten().astype(float)
        pearson_r, pearson_p = pearsonr(flat_a, flat_b)
        spearman_r, spearman_p = spearmanr(flat_a, flat_b)
        results[name] = {
            "pearson": pearson_r,
            "pearson_p": pearson_p,
            "spearman": spearman_r,
            "spearman_p": spearman_p,
        }
    return results


def compute_channel_stats(r, g, b):
    """Per-channel descriptive statistics."""
    stats = {}
    for name, ch in zip(["R", "G", "B"], [r, g, b]):
        flat = ch.flatten().astype(float)
        stats[name] = {
            "mean":   float(np.mean(flat)),
            "std":    float(np.std(flat)),
            "min":    float(np.min(flat)),
            "max":    float(np.max(flat)),
            "median": float(np.median(flat)),
            "p1":     float(np.percentile(flat, 1)),
            "p99":    float(np.percentile(flat, 99)),
            "dynamic_range_db": float(20 * np.log10((np.max(flat) + 1e-6) / (np.std(flat) + 1e-6))),
        }
    return stats


def check_identical_channels(r, g, b):
    """Check if any channels are pixel-identical or near-identical."""
    return {
        "R==G (exact)":  bool(np.array_equal(r, g)),
        "R==B (exact)":  bool(np.array_equal(r, b)),
        "G==B (exact)":  bool(np.array_equal(g, b)),
        "R≈G (atol=2)":  bool(np.allclose(r, g, atol=2)),
        "R≈B (atol=2)":  bool(np.allclose(r, b, atol=2)),
        "G≈B (atol=2)":  bool(np.allclose(g, b, atol=2)),
    }


def compute_difference_maps(r, g, b):
    """Absolute pixel-wise differences between channels."""
    return {
        "R-G": np.abs(r.astype(float) - g.astype(float)),
        "R-B": np.abs(r.astype(float) - b.astype(float)),
        "G-B": np.abs(g.astype(float) - b.astype(float)),
    }


def interpret_results(correlations, stats, identical):
    """
    Heuristic interpretation of channel relationships.
    Returns a verdict string and confidence level.
    """
    pearson_values = [v["pearson"] for v in correlations.values()]
    mean_corr = np.mean(pearson_values)
    min_corr  = np.min(pearson_values)

    std_values = [stats[ch]["std"] for ch in ["R", "G", "B"]]
    std_cv = np.std(std_values) / (np.mean(std_values) + 1e-6)  # coeff of variation of stds

    any_identical = any(identical.values())

    if any_identical or mean_corr > 0.98:
        verdict = "FALSE-COLOR COMPOSITE (single quantity)"
        confidence = "High"
        explanation = (
            "Channels are nearly or exactly identical. The image is almost certainly a "
            "single-polarization intensity mapped through a colormap (e.g. matplotlib viridis/jet). "
            "=> Process as grayscale, then broadcast back to 3ch for model input."
        )
    elif mean_corr > 0.90:
        verdict = "LIKELY FALSE-COLOR COMPOSITE"
        confidence = "Medium"
        explanation = (
            "Channels are highly correlated but not identical. Could be a colormap rendering "
            "with slight gamma or LUT differences per channel, or weakly-independent polarizations. "
            "=> Lean toward grayscale processing; verify with metadata if possible."
        )
    elif mean_corr > 0.60 and std_cv < 0.3:
        verdict = "LIKELY MULTI-POLARIZATION COMPOSITE"
        confidence = "Medium"
        explanation = (
            "Channels show moderate correlation with similar variance — consistent with "
            "e.g. R=VV, G=VH, B=VV/VH (Sentinel-1 quicklook convention). "
            "=> Process channels independently; per-channel pipeline is appropriate."
        )
    elif min_corr < 0.5 or std_cv > 0.4:
        verdict = "MULTI-POLARIZATION COMPOSITE (independent channels)"
        confidence = "High"
        explanation = (
            "Channels show low correlation and/or significantly different variance. "
            "Strong indicator of independent physical polarization channels. "
            "=> Process channels independently; consider ratio channel (R/G) as extra feature."
        )
    else:
        verdict = "AMBIGUOUS — manual inspection recommended"
        confidence = "Low"
        explanation = (
            "Channel relationships don't clearly match either pattern. "
            "Check image metadata/provenance, or inspect the colorbar if available."
        )

    return verdict, confidence, explanation


# ──────────────────────────────────────────────
# Visualisation
# ──────────────────────────────────────────────

def plot_diagnostics(image_path, image, r, g, b,
                     correlations, stats, diff_maps,
                     verdict, confidence, explanation,
                     save=False):

    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor("#0f0f0f")
    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.45, wspace=0.35)

    title_color   = "#e0e0e0"
    label_color   = "#b0b0b0"
    ch_colors     = {"R": "#e05555", "G": "#55c97a", "B": "#5588e0"}
    bg_color      = "#1a1a1a"

    def dark_ax(ax, title=""):
        ax.set_facecolor(bg_color)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.tick_params(colors=label_color, labelsize=8)
        ax.xaxis.label.set_color(label_color)
        ax.yaxis.label.set_color(label_color)
        if title:
            ax.set_title(title, color=title_color, fontsize=9, pad=4)
        return ax

    # ── Row 0: original image + per-channel images ──
    ax_orig = dark_ax(fig.add_subplot(gs[0, 0]), "Original RGB")
    ax_orig.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_orig.axis("off")

    for col, (name, ch, cmap) in enumerate(
        zip(["R channel", "G channel", "B channel"],
            [r, g, b],
            ["Reds_r", "Greens_r", "Blues_r"]), start=1):
        ax = dark_ax(fig.add_subplot(gs[0, col]), name)
        ax.imshow(ch, cmap=cmap)
        ax.axis("off")

    # ── Row 1: histograms ──
    for col, (name, ch) in enumerate(zip(["R", "G", "B"], [r, g, b])):
        ax = dark_ax(fig.add_subplot(gs[1, col]), f"{name} histogram")
        ax.hist(ch.flatten(), bins=128, color=ch_colors[name], alpha=0.85, edgecolor="none")
        ax.set_xlabel("Pixel value")
        ax.set_ylabel("Count")

    # ── Row 1 col 3: difference map means ──
    ax_diff = dark_ax(fig.add_subplot(gs[1, 3]), "Mean |channel difference|")
    diff_names  = list(diff_maps.keys())
    diff_means  = [diff_maps[k].mean() for k in diff_names]
    diff_colors = ["#e08855", "#aa55e0", "#55d0d0"]
    bars = ax_diff.bar(diff_names, diff_means, color=diff_colors, edgecolor="none")
    ax_diff.set_ylabel("Mean abs diff")
    for bar, val in zip(bars, diff_means):
        ax_diff.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f"{val:.1f}", ha="center", color=label_color, fontsize=8)

    # ── Row 2: scatter plots ──
    subsample = 4000
    idx = np.random.choice(r.size, min(subsample, r.size), replace=False)
    rf, gf, bf = r.flatten()[idx], g.flatten()[idx], b.flatten()[idx]

    for col, (name, xa, xb, color) in enumerate([
        ("R vs G", rf, gf, "#e08855"),
        ("R vs B", rf, bf, "#aa55e0"),
        ("G vs B", gf, bf, "#55d0d0"),
    ]):
        ax = dark_ax(fig.add_subplot(gs[2, col]), f"Scatter: {name}")
        ax.scatter(xa, xb, s=2, alpha=0.3, color=color, rasterized=True)
        lim = [0, 255]
        ax.plot(lim, lim, color="#555555", lw=0.8, ls="--")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(name[0]); ax.set_ylabel(name[-1])
        pair_key = f"{name[0]}-{name[-1]}"
        r_val = correlations[pair_key]["pearson"]
        ax.set_title(f"Scatter: {name}  [r={r_val:.3f}]", color=title_color, fontsize=9, pad=4)

    # ── Row 2 col 3: correlation bar chart ──
    ax_corr = dark_ax(fig.add_subplot(gs[2, 3]), "Pearson correlations")
    pair_names = list(correlations.keys())
    pearson_vals = [correlations[k]["pearson"] for k in pair_names]
    colors_corr = ["#e08855", "#aa55e0", "#55d0d0"]
    bars2 = ax_corr.bar(pair_names, pearson_vals, color=colors_corr, edgecolor="none")
    ax_corr.set_ylim(0, 1.1)
    ax_corr.axhline(0.95, color="#e05555", lw=1, ls="--", label="0.95 threshold")
    ax_corr.axhline(0.60, color="#e0aa55", lw=1, ls="--", label="0.60 threshold")
    ax_corr.legend(fontsize=7, labelcolor=label_color, facecolor=bg_color, edgecolor="#333333")
    for bar, val in zip(bars2, pearson_vals):
        ax_corr.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                     f"{val:.3f}", ha="center", color=label_color, fontsize=8)

    # ── Row 3: verdict box spanning full width ──
    ax_verdict = fig.add_subplot(gs[3, :])
    ax_verdict.set_facecolor("#111111")
    for spine in ax_verdict.spines.values():
        spine.set_edgecolor("#444444")
    ax_verdict.axis("off")

    conf_color = {"High": "#55c97a", "Medium": "#e0c455", "Low": "#e05555"}.get(confidence, "#e0e0e0")

    verdict_text = (
        f"VERDICT  [{confidence} confidence]\n\n"
        f"{verdict}\n\n"
        f"{explanation}\n\n"
        f"Pearson:  R-G={correlations['R-G']['pearson']:.4f}   "
        f"R-B={correlations['R-B']['pearson']:.4f}   "
        f"G-B={correlations['G-B']['pearson']:.4f}\n"
        f"Spearman: R-G={correlations['R-G']['spearman']:.4f}   "
        f"R-B={correlations['R-B']['spearman']:.4f}   "
        f"G-B={correlations['G-B']['spearman']:.4f}"
    )

    ax_verdict.text(0.02, 0.95, verdict_text,
                    transform=ax_verdict.transAxes,
                    fontsize=9.5, verticalalignment="top",
                    color=conf_color, fontfamily="monospace",
                    wrap=True,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a1a", edgecolor="#444444"))

    # ── Suptitle ──
    fig.suptitle(
        f"SAR Channel Diagnostic  —  {Path(image_path).name}  "
        f"({image.shape[1]}×{image.shape[0]} px)",
        color=title_color, fontsize=13, y=0.98
    )

    if save:
        diagnostics_dir = Path("diagnostics")
        diagnostics_dir.mkdir(exist_ok=True)
        out_path = diagnostics_dir/ (Path(image_path).stem + "_channel_diagnostic.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n[saved] {out_path}")

    plt.show()
    return fig


# ──────────────────────────────────────────────
# Text report
# ──────────────────────────────────────────────

def print_report(image_path, image, correlations, stats, identical, verdict, confidence, explanation):
    sep = "─" * 60
    print(f"\n{sep}")
    print(f"  SAR CHANNEL DIAGNOSTIC REPORT")
    print(f"  Image : {image_path}")
    print(f"  Shape : {image.shape}  (H×W×C)")
    print(sep)

    print("\n[ Per-channel statistics ]")
    print(f"  {'':4} {'mean':>7} {'std':>7} {'min':>5} {'max':>5} {'p1':>5} {'p99':>5} {'DR(dB)':>8}")
    for ch in ["R", "G", "B"]:
        s = stats[ch]
        print(f"  {ch:4} {s['mean']:7.1f} {s['std']:7.1f} {s['min']:5.0f} "
              f"{s['max']:5.0f} {s['p1']:5.0f} {s['p99']:5.0f} {s['dynamic_range_db']:8.1f}")

    print("\n[ Channel correlations ]")
    print(f"  {'Pair':6} {'Pearson':>9} {'p-value':>12} {'Spearman':>10} {'p-value':>12}")
    for pair, v in correlations.items():
        print(f"  {pair:6} {v['pearson']:9.4f} {v['pearson_p']:12.2e} "
              f"{v['spearman']:10.4f} {v['spearman_p']:12.2e}")

    print("\n[ Identical channel checks ]")
    for k, v in identical.items():
        print(f"  {k}: {v}")

    print(f"\n{sep}")
    print(f"  VERDICT  [{confidence} confidence]")
    print(f"  {verdict}")
    print(f"\n  {explanation}")
    print(sep + "\n")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Diagnose whether SAR quicklook RGB channels are independent polarizations "
                    "or a false-color composite."
    )
    parser.add_argument("--image", required=True, help="Path to the SAR quicklook image (PNG/TIFF/JPG)")
    parser.add_argument("--save",  action="store_true", help="Save the diagnostic figure to disk")
    args = parser.parse_args()

    image_path = args.image
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not load image: {image_path}", file=sys.stderr)
        sys.exit(1)

    if image.ndim != 3 or image.shape[2] != 3:
        print(f"[ERROR] Expected a 3-channel image, got shape {image.shape}", file=sys.stderr)
        sys.exit(1)

    # OpenCV loads BGR — split accordingly
    b, g, r = cv2.split(image)

    correlations = compute_correlations(r, g, b)
    stats        = compute_channel_stats(r, g, b)
    identical    = check_identical_channels(r, g, b)
    diff_maps    = compute_difference_maps(r, g, b)
    verdict, confidence, explanation = interpret_results(correlations, stats, identical)

    print_report(image_path, image, correlations, stats, identical, verdict, confidence, explanation)
    plot_diagnostics(image_path, image, r, g, b,
                     correlations, stats, diff_maps,
                     verdict, confidence, explanation,
                     save=args.save)


if __name__ == "__main__":
    main()