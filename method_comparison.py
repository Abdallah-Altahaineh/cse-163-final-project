"""
Abdallah Altahaineh
CSE 163 Final Project

Research question 1: which sonification method makes the most planets
audible? Compares every combination of three settings:

- pitch range: how far the pitch can move (12, 24 or 48 semitones,
  that is one, two or four octaves) for a dimming of FULL_SCALE_DIMMING
- scaling: whether brightness maps to pitch on a logarithmic scale
  (equal steps in semitones, like a piano) or a linear scale (equal
  steps in Hz)
- playback speed: how many seconds one folded orbit takes to play

A transit counts as audible only if its pitch drop is at least 12 cents
(the same threshold as sonify.py) and the dip lasts at least
MIN_DIP_MS milliseconds in the audio, because people cannot judge the
pitch of very short sounds well (Moore 1973, "Frequency difference
limens for short-duration tones", J. Acoust. Soc. Am. 54, 610-619).
How long the dip lasts in the audio comes from NASA's transit duration:
the transit takes up (duration / orbital period) of each folded orbit,
and the whole orbit plays in the chosen number of seconds.

Log scaling with a 24-semitone range and 10 seconds of playback is the
method sonify.py uses.

Run from the top of the repository: python method_comparison.py
"""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
from scipy.stats import binomtest, chi2

from lightcurves import CLEAN_DIR, FIGURES_DIR, STATS_PATH, load_light_curve
from sonify import (BASE_HZ, JND_CENTS, MAX_SEMITONES, OUTPUT_DIR,
                    SAMPLE_RATE, STARS_PATH, fold_light_curve, load_periods,
                    pitch_stats, semitones_to_hz, synthesize)

RESULTS_PATH = OUTPUT_DIR / "method_comparison.csv"
SUMMARY_PATH = OUTPUT_DIR / "method_summary.csv"
DEMO_DIR = OUTPUT_DIR / "demo"
PLOT_PATH = FIGURES_DIR / "rq1_method_comparison.png"

SCALINGS = ("log", "linear")
RANGES_SEMITONES = (12.0, 24.0, 48.0)
DURATIONS_S = (5.0, 10.0, 20.0)

# A dimming of 2.4% moves the pitch across the whole range. With a
# 24-semitone range on the log scale this is 1 semitone per 0.1%, the
# mapping in sonify.py.
FULL_SCALE_DIMMING = 0.024
MIN_DIP_MS = 100.0

CURRENT_METHOD = ("log", MAX_SEMITONES, 10.0)
DEMO_STARS = (4742414, 8846809)
DEMO_EXCERPT_S = 6.0


def brightness_to_pitch(brightness: np.ndarray, scaling: str,
                        range_semitones: float) -> np.ndarray:
    """
    Converts brightness (1.0 = normal) to pitch in Hz. Normal brightness
    plays at BASE_HZ, and a dimming of FULL_SCALE_DIMMING reaches the
    bottom of the range, which is range_semitones below BASE_HZ. With
    "log" scaling the pitch moves in equal semitone steps; with "linear"
    scaling it moves in equal Hz steps. Brightening moves the pitch up
    by the same amount, and the change is capped at the range.
    """
    dimming = (1 - np.asarray(brightness, dtype=float)) / FULL_SCALE_DIMMING
    dimming = np.clip(dimming, -1, 1)
    if scaling == "log":
        return semitones_to_hz(dimming * range_semitones)
    if scaling == "linear":
        span_hz = BASE_HZ - semitones_to_hz(range_semitones)
        return BASE_HZ - dimming * span_hz
    raise ValueError(f"Unknown scaling: {scaling}")


def dip_ms(transit_hours: float, period_days: float,
           duration_s: float) -> float:
    """
    Returns how many milliseconds a transit lasts in the audio when one
    folded orbit of period_days plays in duration_s seconds.
    """
    return transit_hours / 24 / period_days * duration_s * 1000


def load_timing(path: Path) -> dict:
    """
    Reads the star table and returns a dictionary from each Kepler ID to
    a tuple of (transit duration in hours, orbital period in days). Uses
    the same planet per star as sonify.load_periods: the first one listed
    with a known period.
    """
    stars = pd.read_csv(path)
    stars = stars.dropna(subset=["koi_period", "koi_duration"])
    stars = stars.drop_duplicates("kepid")
    return {int(row.kepid): (row.koi_duration, row.koi_period)
            for row in stars.itertuples()}


def evaluate(folded: pd.DataFrame, timing: tuple, scaling: str,
             range_semitones: float, duration_s: float) -> dict:
    """
    Sonifies one folded light curve (columns phase and brightness) with
    the given method and returns its pitch drop in cents, how long the
    dip lasts in milliseconds, and whether it is audible. timing is a
    tuple of (transit duration in hours, orbital period in days).
    """
    curve = folded[["phase"]].copy()
    curve["pitch_hz"] = brightness_to_pitch(folded["brightness"], scaling,
                                            range_semitones)
    drop_cents = pitch_stats(curve)["pitch_drop_semitones"] * 100
    length_ms = dip_ms(timing[0], timing[1], duration_s)
    return {
        "drop_cents": drop_cents,
        "dip_ms": length_ms,
        "audible": bool(drop_cents >= JND_CENTS
                        and length_ms >= MIN_DIP_MS),
    }


def compare_methods(folds: dict, labels: dict,
                    timings: dict) -> pd.DataFrame:
    """
    Evaluates every method on every star. folds maps each star ID to its
    folded light curve, labels maps each star ID to NASA's label, and
    timings maps each star ID to (transit hours, period days). Returns
    one row per star per method.
    """
    rows = []
    for star_id, folded in folds.items():
        for scaling, range_st, duration in product(
                SCALINGS, RANGES_SEMITONES, DURATIONS_S):
            row = {"star_id": star_id, "label": labels[star_id],
                   "scaling": scaling, "range_semitones": range_st,
                   "duration_s": duration}
            row.update(evaluate(folded, timings[star_id], scaling,
                                range_st, duration))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per method with the share of confirmed planets and
    of false positives that are audible, best method first. Ties are
    broken by the median pitch drop of the confirmed planets.
    """
    keys = ["scaling", "range_semitones", "duration_s"]
    confirmed = results[results["label"] == "CONFIRMED"]
    false_pos = results[results["label"] != "CONFIRMED"]
    summary = confirmed.groupby(keys).agg(
        confirmed_audible=("audible", "mean"),
        median_drop_cents=("drop_cents", "median"),
        median_dip_ms=("dip_ms", "median"))
    summary["false_positive_audible"] = false_pos.groupby(keys)[
        "audible"].mean()
    summary = summary.reset_index()
    return summary.sort_values(["confirmed_audible", "median_drop_cents"],
                               ascending=False).reset_index(drop=True)


def audible_table(results: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a table of whether each confirmed planet (row) is audible
    under each method (column), as 0 or 1.
    """
    confirmed = results[results["label"] == "CONFIRMED"]
    table = confirmed.pivot_table(
        index="star_id",
        columns=["scaling", "range_semitones", "duration_s"],
        values="audible", aggfunc="first")
    return table.astype(int)


def cochrans_q(table: pd.DataFrame) -> tuple:
    """
    Cochran's Q test of whether the share of successes differs between
    the columns of a 0/1 table (rows are subjects, columns are
    treatments). Returns (Q, p-value). If no row ever changes between
    columns, the methods cannot differ, so this returns (0.0, 1.0).
    """
    values = table.to_numpy()
    k = values.shape[1]
    col_totals = values.sum(axis=0)
    row_totals = values.sum(axis=1)
    total = values.sum()
    denominator = k * total - (row_totals ** 2).sum()
    if denominator == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * (col_totals ** 2).sum() - total ** 2) / denominator
    return float(q), float(chi2.sf(q, k - 1))


def mcnemar_exact(first: pd.Series, second: pd.Series) -> float:
    """
    Exact McNemar test comparing two methods on the same stars. first
    and second are 0/1 values for each star. Returns the two-sided
    p-value, which is 1.0 when the methods never disagree.
    """
    only_first = int(((first == 1) & (second == 0)).sum())
    only_second = int(((first == 0) & (second == 1)).sum())
    if only_first + only_second == 0:
        return 1.0
    return binomtest(only_first, only_first + only_second, 0.5).pvalue


def method_of(row: pd.Series) -> tuple:
    """
    Returns the method in a summary row as (scaling, range_semitones,
    duration_s).
    """
    return (row["scaling"], float(row["range_semitones"]),
            float(row["duration_s"]))


def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    """
    Plots the share of confirmed planets that are audible under each
    method as grouped bars, one panel per playback speed, and saves the
    plot to the given path.
    """
    data = summary.copy()
    data["pitch range"] = data["range_semitones"].astype(int).astype(str) \
        + " semitones"
    data["playback"] = data["duration_s"].astype(int).astype(str) \
        + " seconds"
    data["percent audible"] = data["confirmed_audible"] * 100
    grid = sns.catplot(data=data, x="pitch range", y="percent audible",
                       hue="scaling", col="playback", kind="bar",
                       order=[f"{int(r)} semitones"
                              for r in RANGES_SEMITONES],
                       col_order=[f"{int(d)} seconds" for d in DURATIONS_S],
                       height=4, aspect=0.9)
    grid.set(ylim=(0, 100))
    grid.set_axis_labels("Pitch range", "Confirmed planets audible (%)")
    grid.figure.suptitle("Share of confirmed planets audible by method",
                         y=1.03)
    grid.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(grid.figure)


def save_demo(folds: dict, method: tuple, folder: Path) -> None:
    """
    Writes a short WAV clip for each demo star using the given method, a
    tuple of (scaling, range_semitones, duration_s). Each clip is the
    DEMO_EXCERPT_S seconds around the middle of the full sound, where
    the folded transit is, so the demo fits in a short presentation.
    """
    scaling, range_st, duration = method
    folder.mkdir(parents=True, exist_ok=True)
    for star_id in DEMO_STARS:
        pitch = brightness_to_pitch(folds[star_id]["brightness"], scaling,
                                    range_st)
        audio = synthesize(pitch, duration_s=duration)
        half = int(DEMO_EXCERPT_S * SAMPLE_RATE / 2)
        middle = len(audio) // 2
        clip = audio[middle - half:middle + half].copy()
        fade = int(0.05 * SAMPLE_RATE)
        ramp = np.linspace(0, 1, fade)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
        sf.write(folder / f"{star_id}.wav", clip, SAMPLE_RATE)


def main() -> None:
    """
    Compares every method on every star, prints the results and the
    statistical tests, and saves the tables, the plot and demo clips
    made with the best method.
    """
    periods = load_periods(STARS_PATH)
    timings = load_timing(STARS_PATH)
    stats = pd.read_csv(STATS_PATH)
    labels = dict(zip(stats["kepid"].astype(int), stats["koi_disposition"]))

    folds = {}
    for path in sorted(CLEAN_DIR.glob("*.csv")):
        star_id = int(path.stem)
        if star_id in periods and star_id in labels and star_id in timings:
            folds[star_id] = fold_light_curve(load_light_curve(path),
                                              periods[star_id])

    results = compare_methods(folds, labels, timings)
    results.to_csv(RESULTS_PATH, index=False)
    summary = summarize(results)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))

    table = audible_table(results)
    q, p = cochrans_q(table)
    print(f"\nCochran's Q across all {table.shape[1]} methods: "
          f"Q = {q:.2f}, p = {p:.4g}")

    best = method_of(summary.iloc[0])
    p_best = mcnemar_exact(table[best], table[CURRENT_METHOD])
    print("Best method:", best, "| current method:", CURRENT_METHOD)
    print(f"McNemar exact test, best vs current: p = {p_best:.4g}")

    worst = method_of(summary.iloc[-1])
    p_worst = mcnemar_exact(table[best], table[worst])
    print("Worst method:", worst)
    print(f"McNemar exact test, best vs worst: p = {p_worst:.4g}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(summary, PLOT_PATH)
    print("Saved plot to", PLOT_PATH)
    save_demo(folds, best, DEMO_DIR)
    print("Saved demo clips to", DEMO_DIR)


if __name__ == "__main__":
    main()
