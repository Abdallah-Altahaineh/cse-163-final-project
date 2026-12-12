"""
Hari - CSE 163 Final Project
Tests for q3_classifiers.py using fake stars and small score lists
where the correct answers are known.
"""
import numpy as np
import pandas as pd

import q3_classifiers as q3


def fake_star(depth: float, period: float = 10.0) -> pd.DataFrame:
    """
    Creates a fake light curve where, every period days, the brightness
    drops by depth for 0.25 days, with a little random noise added.
    """
    np.random.seed(0)
    time = np.arange(0, 90, 0.0204)
    brightness = np.ones(len(time))
    for start in np.arange(period, 90, period):
        in_dip = (time > start) & (time < start + 0.25)
        brightness[in_dip] = 1 - depth
    brightness = brightness + np.random.normal(0, 0.0001, len(time))
    return pd.DataFrame({'time_days': time, 'brightness': brightness})


def test_brightness_dip() -> None:
    """
    A star whose brightness decreases by 0.005 should have a
    depth of about 0.005, and the dip should be prominent
    against the noise.
    """
    features = q3.brightness_features(fake_star(0.005), 10.0)
    assert abs(features['depth'] - 0.005) < 0.0005
    assert features['depth_to_scatter'] > 10


def test_brightness_flat() -> None:
    """
    A star with no dip should have a depth close to 0 (just noise).
    """
    features = q3.brightness_features(fake_star(0.0), 10.0)
    assert features['depth'] < 0.0005


def test_compare_models() -> None:
    """
    Identical scores should give the 'identically' message, and
    different scores should run the paired t-test.
    """
    same = q3.compare_models(np.array([0.8, 0.7]), np.array([0.8, 0.7]))
    assert 'identically' in same
    different = q3.compare_models(np.array([0.8, 0.7, 0.9]),
                                  np.array([0.6, 0.6, 0.7]))
    assert different.startswith('Paired t-test')


def main() -> None:
    """
    Runs every test.
    """
    test_brightness_dip()
    test_brightness_flat()
    test_compare_models()
    print('All tests passed!')


if __name__ == '__main__':
    main()
