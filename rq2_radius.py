"""
RQ2: What is the smallest planet radius that is still audible?

Reads output/method_comparison.csv (one row per star x sonification
setting) and keeps the best method from RQ1: log scaling, 48 semitones,
20 second clip. Each star is joined to its Kepler KOI (planet radius,
orbital period, transit duration) and the script:

  1. lists audibility by planet radius for the confirmed planets,
  2. finds the best single cutoff on radius, on period, and on the
     transit duty cycle (duration / period), and how often each one
     predicts audibility correctly,
  3. saves a summary table and two figures to output/.

"""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

METHOD_CSV = os.path.join("output", "method_comparison.csv")
KOI_CSV = os.path.join("data", "koi_rq2.csv")
OUT_DIR = "output"

# Best method from RQ1
BEST_SCALING = "log"
BEST_SEMITONES = 48
BEST_DURATION_S = 20

# Audibility thresholds used by the sonification step (B's code). They
# are only drawn on the figure; the 'audible' column itself is used for
# all results.
MIN_DROP_CENTS = 12
MIN_DIP_MS = 100

RADIUS_BINS = [0, 1, 1.5, 2, 3, np.inf]
RADIUS_LABELS = ["<1", "1-1.5", "1.5-2", "2-3", ">3"]

AUDIBLE_COLOR = "#257de0"
MISSED_COLOR = "#f47230"
INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def load_best_method(path):
    """Returns the method-comparison rows for the best method only."""
    df = pd.read_csv(path)
    mask = ((df["scaling"] == BEST_SCALING)
            & (df["range_semitones"] == BEST_SEMITONES)
            & (df["duration_s"] == BEST_DURATION_S))
    best = df[mask].copy()
    best["audible"] = best["audible"].astype(str).str.lower() == "true"
    return best


def match_kois(best, koi):
    """
    Joins each star to the KOI whose duty cycle (transit duration /
    period) best matches the dip length in its clip. Returns one row per
    star with koi_prad, koi_period, koi_duration and duty_cycle added.
    """
    merged = best.merge(koi, left_on="star_id", right_on="kepid")
    merged["duty_cycle"] = (merged["koi_duration"] / 24
                            / merged["koi_period"])
    clip_ms = merged["duration_s"] * 1000
    merged["match_error"] = (merged["duty_cycle"]
                             - merged["dip_ms"] / clip_ms).abs()
    merged = merged.sort_values("match_error")
    return merged.groupby("star_id").head(1).reset_index(drop=True)


def best_single_cutoff(values, audible):
    """
    Tries every observed value of `values` as a cutoff, in both
    directions (audible above it, or audible below it), and returns
    (accuracy, cutoff, direction) for the most accurate one.
    """
    values = np.asarray(values, dtype=float)
    audible = np.asarray(audible, dtype=bool)
    best = (0.0, None, None)
    for cut in np.unique(values):
        for direction in ["above", "below"]:
            if direction == "above":
                predicted = values >= cut
            else:
                predicted = values <= cut
            accuracy = (predicted == audible).mean()
            if accuracy > best[0]:
                best = (accuracy, cut, direction)
    return best


def audibility_by_radius(planets):
    """Returns audible count, total and rate for each radius bin."""
    binned = planets.assign(radius_bin=pd.cut(
        planets["koi_prad"], RADIUS_BINS, labels=RADIUS_LABELS,
        right=False))
    table = binned.groupby("radius_bin", observed=False)["audible"].agg(
        audible="sum", total="count")
    table["rate"] = table["audible"] / table["total"]
    return table.reset_index()


def style_axes(ax):
    """Recessive grid and axes, plain numbers on log axes."""
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY_INK)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(ScalarFormatter())


def scatter_audible(ax, df, x, y):
    """Plots audible and inaudible points in their two colors."""
    for flag, color, label in [(True, AUDIBLE_COLOR, "Audible"),
                               (False, MISSED_COLOR, "Not audible")]:
        part = df[df["audible"] == flag]
        ax.scatter(part[x], part[y], s=55, color=color,
                   edgecolor="white", linewidth=1, label=label, zorder=3)


def label_missed(ax, df, x, y):
    """Writes the KOI name next to each inaudible point."""
    for _, row in df[~df["audible"]].iterrows():
        ax.annotate(row["kepoi_name"], (row[x], row[y]),
                    textcoords="offset points", xytext=(7, 4),
                    color=INK, fontsize=8)


def plot_radius_period(planets, path):
    """Figure 1: orbital period vs. radius for confirmed planets."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    scatter_audible(ax, planets, "koi_period", "koi_prad")
    label_missed(ax, planets, "koi_period", "koi_prad")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axes(ax)
    ax.set_xlabel("Orbital period (days, log scale)", color=SECONDARY_INK)
    ax.set_ylabel("Planet radius (Earth radii, log scale)",
                  color=SECONDARY_INK)
    ax.set_title("Audibility tracks orbit length, not planet size",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, labelcolor=SECONDARY_INK, fontsize=9,
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_thresholds(planets, path):
    """Figure 2: dip length vs. pitch drop with the audibility limits."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axvline(MIN_DIP_MS, color=AXIS, linestyle="--", linewidth=1)
    ax.axhline(MIN_DROP_CENTS, color=AXIS, linestyle="--", linewidth=1)
    scatter_audible(ax, planets, "dip_ms", "drop_cents")
    label_missed(ax, planets, "dip_ms", "drop_cents")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(MIN_DROP_CENTS / 2, planets["drop_cents"].max() * 1.6)
    style_axes(ax)
    ax.text(MIN_DIP_MS * 1.05, MIN_DROP_CENTS / 1.7,
            str(MIN_DIP_MS) + " ms minimum", color=SECONDARY_INK,
            fontsize=8)
    ax.text(planets["dip_ms"].min(), MIN_DROP_CENTS * 1.08,
            str(MIN_DROP_CENTS) + " cent minimum", color=SECONDARY_INK,
            fontsize=8)
    ax.set_xlabel("Dip length in the clip (ms, log scale)",
                  color=SECONDARY_INK)
    ax.set_ylabel("Pitch drop (cents, log scale)", color=SECONDARY_INK)
    ax.set_title("Missed planets fail on dip length, not pitch drop",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, labelcolor=SECONDARY_INK, fontsize=9,
              loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_rq2(method_csv, koi_csv, out_dir):
    """Runs the RQ2 analysis and returns a dict of results."""
    os.makedirs(out_dir, exist_ok=True)
    stars = match_kois(load_best_method(method_csv), pd.read_csv(koi_csv))
    planets = stars[stars["label"] == "CONFIRMED"]

    by_radius = audibility_by_radius(planets)
    by_radius.to_csv(os.path.join(out_dir, "rq2_audibility_by_radius.csv"),
                     index=False)
    cols = ["star_id", "kepoi_name", "label", "koi_prad", "koi_period",
            "koi_duration", "duty_cycle", "drop_cents", "dip_ms", "audible"]
    stars[cols].sort_values("koi_prad").to_csv(
        os.path.join(out_dir, "rq2_matched_stars.csv"), index=False)

    cutoffs = {}
    for name, col in [("radius", "koi_prad"), ("period", "koi_period"),
                      ("duty cycle", "duty_cycle")]:
        cutoffs[name] = best_single_cutoff(planets[col], planets["audible"])

    plot_radius_period(planets, os.path.join(out_dir, "rq2_radius_period.png"))
    plot_thresholds(planets, os.path.join(out_dir, "rq2_thresholds.png"))

    audible = planets[planets["audible"]]
    return {"n_planets": len(planets),
            "n_audible": int(planets["audible"].sum()),
            "smallest_audible": audible.nsmallest(1, "koi_prad"),
            "missed": planets[~planets["audible"]],
            "baseline": max(planets["audible"].mean(),
                            1 - planets["audible"].mean()),
            "cutoffs": cutoffs,
            "by_radius": by_radius}


def main():
    res = run_rq2(METHOD_CSV, KOI_CSV, OUT_DIR)
    small = res["smallest_audible"].iloc[0]
    print("RQ2 (best method), confirmed planets:", res["n_audible"], "of",
          res["n_planets"], "audible")
    print("Smallest audible planet:", small["kepoi_name"],
          small["koi_prad"], "Earth radii")
    print("Not audible:")
    for _, row in res["missed"].iterrows():
        print("  ", row["kepoi_name"], "radius", row["koi_prad"],
              "period", round(row["koi_period"], 1), "d, dip",
              round(row["dip_ms"]), "ms, drop",
              round(row["drop_cents"]), "cents")
    print("Audible by radius bin:")
    print(res["by_radius"].to_string(index=False))
    print("Accuracy of 'always audible':", round(res["baseline"], 2))
    for name, (acc, cut, direction) in res["cutoffs"].items():
        print("Best", name, "cutoff: audible if", direction,
              round(cut, 4), "-> accuracy", round(acc, 2))


if __name__ == "__main__":
    main()
