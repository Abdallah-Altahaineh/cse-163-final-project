# Can You Hear a Planet?

**CSE 163 Final Project** · Hamza Ali, Abdallah Altahaineh, Hariharan Seemakurthy

Astronomers usually find exoplanets by watching for tiny dips in a star's
brightness when a planet passes in front of it. Those dips are read from
graphs, which shuts out blind and low-vision people. This project turns
NASA Kepler brightness data into sound: a steady star plays a steady tone,
and a transiting planet makes the pitch drop.

We answer three research questions:

1. **RQ1:** Which way of mapping brightness to pitch makes transits easiest to hear?
2. **RQ2:** What is the smallest planet that is still audible?
3. **RQ3:** Can sound alone tell real planets from false positives as well as brightness data can?

The full write-up is in our report. This README explains how to run the code.

---

## 1. Setup

### Python and libraries

We developed with Python 3.11+ (tested on 3.13). Install the libraries with:

```bash
pip install -r requirements.txt
```

or install them one by one:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn soundfile lightkurve pytest flake8
```

`soundfile` writes the WAV files. `lightkurve` is only needed if the light
curves have to be downloaded again (see below).

### Data

**All data needed to reproduce our results is already in the repository**,
so no download is required:

| Path | What it is |
| --- | --- |
| `data/koi_cumulative.csv` | NASA Exoplanet Archive KOI cumulative table (raw) |
| `data/lightcurves/raw/` | Raw Kepler light curves for our 50 sampled stars, one CSV per star |
| `data/lightcurves/clean/` | The same light curves after cleaning |
| `data/koi_rq2.csv` | Every KOI on our 50 sampled stars (73 rows) from `data/koi_cumulative.csv`, keeping only `kepid`, `kepoi_name`, `koi_disposition`, `koi_prad`, `koi_period` and `koi_duration`. Used by `rq2_radius.py` to look up each planet's radius, period and transit duration |

If `data/koi_cumulative.csv` is deleted, `data_pipeline.py` downloads it
again from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).
If a raw light curve is missing, `light_curves.py` downloads it from MAST with
Lightkurve (this needs internet and can take a long time).

---

## 2. How to run the project

**Run every command from the top folder of the repository** (the folder
that contains this README). All scripts use paths relative to it.

Run the scripts in this order. Each step reads files written by the steps
before it. Every step's outputs are also already in the repository, so you
can run any single step on its own.

| Step | Command | What it does | Main outputs |
| --- | --- | --- | --- |
| 1 | `python data_pipeline.py` | Loads the KOI table, keeps CONFIRMED and FALSE POSITIVE rows, handles missing data, prints the EDA summary and saves the KOI plots | `data/koi_clean.csv`, `data/stars.csv`, `figures/radius_by_disposition.png`, `figures/depth_vs_period.png` |
| 2 | `python light_curves.py` | Draws the balanced 50-star sample (25 confirmed, 25 false positives, seed 163), loads or downloads each light curve and cleans it | `data/sample_kois.csv`, `data/lightcurves/clean/`, `data/light_curve_stats.csv`, `figures/raw_vs_clean_light_curve.png`, `figures/folded_transit.png` |
| 3 | `python lightcurves.py` | EDA of the light curves: missing data and brightness summaries | Printed summary |
| 4 | `python sonify.py` | Folds each light curve on its orbital period and turns it into a WAV file | `output/audio/<kepid>.wav`, `output/sonified.csv`, `figures/pitch_curve_4742414.png`, `figures/light_curve_4742414.png` |
| 5 | `python audio_features.py` | Measures the audio features (pitch drop, noise, dip-to-noise ratio) for each star and adds NASA's label | `audio_features.csv` |
| 6 | `python audio_EDA.py` | EDA of the audio features by class | `figures/depth_by_class.png`, `figures/noise_vs_depth.png` |
| 7 | `python join_eda.py` | Joins the KOI table, light curves and sonified output on `kepid`, and compares catalog depth with observed depth | `output/joined.csv`, `figures/catalog_vs_observed_depth.png`, `figures/observed_depth_by_class.png` |
| 8 | `python method_comparison.py` | **RQ1.** Compares 18 sonification methods (2 scalings × 3 pitch ranges × 3 playback lengths) on all 50 stars and runs Cochran's Q and McNemar tests | `output/method_comparison.csv`, `output/method_summary.csv`, `figures/rq1_method_comparison.png`, `output/demo/*.wav` |
| 9 | `python rq2_radius.py` | **RQ2.** Uses the best RQ1 method and checks how audibility depends on planet radius, period and duty cycle | `output/rq2_audibility_by_radius.csv`, `output/rq2_matched_stars.csv`, `output/rq2_radius_period.png`, `output/rq2_thresholds.png` |
| 10 | `python q3_classifiers.py` | **RQ3.** Trains decision trees on audio features and on brightness features with the same 5-fold cross-validation and compares them | `q3_results.csv`, `q3_accuracy_comparison.png` |

To run everything at once on macOS or Linux:

```bash
python data_pipeline.py && python light_curves.py && python lightcurves.py && \
python sonify.py && python audio_features.py && python audio_EDA.py && \
python join_eda.py && python method_comparison.py && python rq2_radius.py && \
python q3_classifiers.py
```

With the data in the repository, the whole pipeline runs in a few minutes and
needs no internet.

### Listening to the results

- `output/audio/` has one WAV file per star from our original sonification.
- `output/demo/4742414.wav` (a confirmed planet) and `output/demo/8846809.wav`
  (a false positive) are the demo clips made with the best RQ1 method.

---

## 3. Running the tests

Each test file can be run directly:

```bash
python test_data_pipeline.py
python test_light_curves.py
python test_join_eda.py
python test_sonify.py
python test_audio_features.py
python test_method_comparison.py
python test_rq2.py
python test_q3_classifiers.py
```

or all together with pytest:

```bash
pytest
```

There are 55 tests in total. They use small made-up data (including
`tests/sample_lightcurve.csv`) whose correct answers are known in advance.

To check code style:

```bash
flake8
```

---

## 4. Files

### Analysis modules

| File | Description |
| --- | --- |
| `data_pipeline.py` | Loads (or downloads) the KOI cumulative table, filters to CONFIRMED and FALSE POSITIVE, counts and drops missing data, prints summary statistics and saves the KOI EDA plots. |
| `light_curves.py` | Picks the balanced 50-star sample, loads or downloads each Kepler light curve with Lightkurve, cleans it (drop missing values, normalize, remove slow trends, remove upward outliers) and saves raw and clean versions. |
| `lightcurves.py` | Light curve EDA and shared helpers: folder paths, loading a light curve and plotting one transit. Used by `sonify.py` and `method_comparison.py`. |
| `sonify.py` | Folds each light curve on its orbital period, maps brightness to pitch (440 Hz at normal brightness), writes WAV files and measures each star's pitch drop. Its functions are reused by the later scripts. |
| `audio_features.py` | Builds `audio_features.csv`: one row per star with pitch drop, noise, dip-to-noise ratio, whether the drop is audible, and NASA's label. |
| `audio_EDA.py` | EDA of `audio_features.csv`: size, missing data, summaries and plots comparing confirmed planets with false positives. |
| `join_eda.py` | Joins the three datasets on `kepid`, measures each star's observed transit depth and compares it with NASA's catalog depth. |
| `method_comparison.py` | RQ1: tests every combination of scaling, pitch range and playback length, applies the audibility rule (at least 12 cents for at least 100 ms) and runs the statistical tests. |
| `rq2_radius.py` | RQ2: finds the smallest audible planet and the best single cutoff on radius, period and duty cycle for predicting audibility. |
| `q3_classifiers.py` | RQ3: computes brightness features from the folded light curves, trains audio and brightness decision trees and compares them. |

### Test files

| File | Tests |
| --- | --- |
| `test_data_pipeline.py` | Filtering, missing-data counts, summaries and plots on a hand-made KOI table (7 tests) |
| `test_light_curves.py` | Cleaning, folding and sampling on a synthetic light curve with a known transit (9 tests) |
| `test_join_eda.py` | Observed depth and the join on small made-up stars (7 tests) |
| `test_sonify.py` | Brightness-to-pitch mapping, folding and pitch statistics (14 tests) |
| `test_audio_features.py` | Audio features on fake stars with and without a dip (3 tests) |
| `test_method_comparison.py` | Log and linear mappings, dip length, audibility and the statistical tests (8 tests) |
| `test_rq2.py` | Best-method filtering, KOI matching and the cutoff search (4 tests) |
| `test_q3_classifiers.py` | Brightness features and the model comparison (3 tests) |
| `tests/sample_lightcurve.csv` | Small made-up light curve used by `test_sonify.py` |

### Other files

| File or folder | Description |
| --- | --- |
| `figures/` | All plots used in the EDA and report |
| `output/` | Generated tables, audio clips and RQ2 figures |
| `eda.pdf` | Our Part 2 EDA report |
| `hari_report.md` | Working notes for the audio feature EDA and RQ3 |
| `requirements.txt` | Python libraries needed to run the project |
