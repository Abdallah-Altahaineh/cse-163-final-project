"""
Hari - CSE 163 Final Project, Research Question 3

Trains a decision tree on audio features and a
decision tree on matching brightness features,
scores both with the same stratified cross-validation
folds and saves a bar chart of the results.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from sonify import fold_light_curve, load_periods

AUDIO_FEATURES = ['pitch_drop_semitones', 'noise_hz', 'dip_to_noise']
BRIGHTNESS_FEATURES = ['depth', 'scatter', 'depth_to_scatter']
# Tree depths to try; None means no limit.
MAX_DEPTHS = [2, 3, None]
N_FOLDS = 5
SEED = 0


def brightness_features(df: pd.DataFrame, period_days: float) -> dict:
    """
    Folds one star's light curve and measures its brightness dip:
    depth , scatter, and depth divided by scatter.
    """
    folded = fold_light_curve(df, period_days)
    outside = folded[folded['phase'].abs() > 0.1]
    normal = outside['brightness'].median()
    depth = normal - folded['brightness'].min()
    scatter = outside['brightness'].std()
    return {'depth': depth, 'scatter': scatter,
            'depth_to_scatter': depth / scatter}


def build_brightness_table(folder: str, periods: dict) -> pd.DataFrame:
    """
    Measures the brightness features for every light curve CSV in the
    folder and returns one row per star, with its kepid.
    """
    rows = []
    for name in os.listdir(folder):
        if not name.endswith('.csv'):
            continue
        kepid = int(name[:-4])
        df = pd.read_csv(os.path.join(folder, name))
        row = brightness_features(df, periods[kepid])
        row['kepid'] = kepid
        rows.append(row)
    return pd.DataFrame(rows)


def fold_scores(data: pd.DataFrame, features: list, max_depth,
                folds: StratifiedKFold) -> np.ndarray:
    """
    Trains and tests a decision tree on each of the 5 groups and returns
    its accuracy on each one.
    """
    labels = data['koi_disposition'] == 'CONFIRMED'
    scores = []
    for train_rows, test_rows in folds.split(data, labels):
        train = data.iloc[train_rows]
        test = data.iloc[test_rows]
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=0)
        model.fit(train[features], labels.iloc[train_rows])
        predictions = model.predict(test[features])
        scores.append(accuracy_score(labels.iloc[test_rows], predictions))
    return np.array(scores)


def compare_models(audio: np.ndarray, brightness: np.ndarray) -> str:
    """
    Runs a paired t-test on the per-fold scores of the two models and
    returns a sentence describing the result.
    """
    if np.allclose(audio, brightness):
        return ('Both models scored identically on every fold, so the '
                'paired t-test cannot be computed (all differences are 0).')
    result = ttest_rel(audio, brightness)
    t = round(result.statistic, 2)
    p = round(result.pvalue, 3)
    return f'Paired t-test: t = {t}, p = {p}'


def plot_comparison(results: pd.DataFrame, path: str) -> None:
    """
    Saves a grouped bar chart of mean balanced accuracy for the audio and
    brightness models at each tree depth, with a dashed line at 0.5.
    """
    labels = []
    for depth in MAX_DEPTHS:
        if depth is None:
            labels.append('No limit')
        else:
            labels.append(str(depth))
    x = np.arange(len(results))
    width = 0.35
    plt.figure(figsize=(7, 4.5))
    plt.bar(x - width / 2, results['audio_mean'], width,
            yerr=results['audio_std'], label='Audio features')
    plt.bar(x + width / 2, results['brightness_mean'], width,
            yerr=results['brightness_std'],
            label='Brightness features')
    plt.axhline(0.5, color='gray', linestyle='--',
                label='Random guessing (0.5)')
    plt.xticks(x, labels)
    plt.xlabel('Decision tree max depth')
    plt.ylabel('Balanced accuracy')
    plt.ylim(0, 1.15)
    plt.title('Confirmed planet vs false positive: audio vs brightness')
    plt.legend(loc='upper center', ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    """
    Builds the brightness features, joins them with the audio features,
    scores both decision trees at each depth, and prints the comparison
    """
    periods = load_periods('data/stars.csv')
    brightness = build_brightness_table('data/lightcurves/clean', periods)
    audio = pd.read_csv('audio_features.csv')
    data = audio.merge(brightness, on='kepid')
    print(f'Stars: {len(data)}')
    print(data['koi_disposition'].value_counts())

    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                            random_state=SEED)
    rows = []
    for max_depth in MAX_DEPTHS:
        audio_scores = fold_scores(data, AUDIO_FEATURES, max_depth, folds)
        bright_scores = fold_scores(data, BRIGHTNESS_FEATURES, max_depth,
                                    folds)
        print(f'\nmax_depth = {max_depth}')
        audio_mean = round(audio_scores.mean(), 2)
        bright_mean = round(bright_scores.mean(), 2)
        print(f'  Audio:      {audio_scores.round(2)} mean {audio_mean}')
        print(f'  Brightness: {bright_scores.round(2)} mean {bright_mean}')
        print('  ' + compare_models(audio_scores, bright_scores))
        rows.append({'max_depth': max_depth,
                     'audio_mean': audio_scores.mean(),
                     'audio_std': audio_scores.std(),
                     'brightness_mean': bright_scores.mean(),
                     'brightness_std': bright_scores.std()})

    results = pd.DataFrame(rows)
    results.to_csv('q3_results.csv', index=False)
    plot_comparison(results, 'q3_accuracy_comparison.png')
    print('\nSaved q3_results.csv and q3_accuracy_comparison.png')


if __name__ == '__main__':
    main()
