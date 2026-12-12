"""
Abdallah Altahaineh
CSE 163 Final Project

Tests for method_comparison.py, using small made-up inputs where the
right answers are known by hand.

Run from the top of the repository: python test_method_comparison.py
"""

import math

import numpy as np
import pandas as pd

from method_comparison import (FULL_SCALE_DIMMING, brightness_to_pitch,
                               cochrans_q, dip_ms, evaluate, mcnemar_exact,
                               summarize)
from sonify import BASE_HZ, brightness_to_hz, semitones_to_hz


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    """
    Returns True if a and b are within tol of each other.
    """
    return math.isclose(a, b, abs_tol=tol)


def test_log_matches_sonify() -> None:
    """
    Log scaling with a 24-semitone range is the mapping in sonify.py, so
    both should give the same pitch for the same brightness.
    """
    brightness = np.array([1.0, 0.999, 0.99, 1.002])
    pitch = brightness_to_pitch(brightness, "log", 24.0)
    assert np.allclose(pitch, brightness_to_hz(brightness))


def test_linear_scaling() -> None:
    """
    Linear scaling moves in equal Hz steps: normal brightness plays at
    BASE_HZ, a full-scale dimming reaches the bottom of the range, and
    half of that dimming lands exactly halfway between them in Hz.
    """
    bottom = semitones_to_hz(12.0)
    brightness = np.array([1.0, 1 - FULL_SCALE_DIMMING,
                           1 - FULL_SCALE_DIMMING / 2, 0.5])
    pitch = brightness_to_pitch(brightness, "linear", 12.0)
    assert close(pitch[0], BASE_HZ)
    assert close(pitch[1], bottom)
    assert close(pitch[2], (BASE_HZ + bottom) / 2)
    assert close(pitch[3], bottom)


def test_unknown_scaling() -> None:
    """
    An unknown scaling name raises a ValueError.
    """
    try:
        brightness_to_pitch(np.array([1.0]), "cubic", 24.0)
        assert False, "expected a ValueError"
    except ValueError:
        pass


def test_dip_ms() -> None:
    """
    A 2.4-hour transit is a tenth of a 1-day orbit, so with 10 seconds
    of playback it lasts 1 second (1000 ms).
    """
    assert close(dip_ms(2.4, 1.0, 10.0), 1000.0)
    assert close(dip_ms(2.4, 1.0, 5.0), 500.0)


def test_evaluate() -> None:
    """
    A 0.5% dip is 5 semitones (500 cents) with log scaling and a
    24-semitone range. It is audible when the transit lasts long enough
    in the audio, and not audible when it is too short.
    """
    phase = np.linspace(-0.5, 0.5, 200)
    brightness = np.where(np.abs(phase) < 0.01, 0.995, 1.0)
    folded = pd.DataFrame({"phase": phase, "brightness": brightness})
    long_dip = evaluate(folded, (2.4, 1.0), "log", 24.0, 10.0)
    assert close(long_dip["drop_cents"], 500.0)
    assert long_dip["audible"]
    short_dip = evaluate(folded, (0.24, 10.0), "log", 24.0, 10.0)
    assert close(short_dip["dip_ms"], 10.0)
    assert not short_dip["audible"]


def test_cochrans_q() -> None:
    """
    With two methods where 3 stars are audible only under the first,
    Cochran's Q is 3 (the same as McNemar's chi-square). If the methods
    never disagree, Q is 0 and the p-value is 1.
    """
    table = pd.DataFrame({"a": [1, 1, 1, 0], "b": [0, 0, 0, 0]})
    q, p = cochrans_q(table)
    assert close(q, 3.0)
    assert 0 < p < 1
    same = pd.DataFrame({"a": [1, 0, 1], "b": [1, 0, 1]})
    assert cochrans_q(same) == (0.0, 1.0)


def test_mcnemar_exact() -> None:
    """
    3 disagreements all in one direction give a two-sided exact p-value
    of 2 * (1/2)^3 = 0.25. No disagreements give 1.
    """
    first = pd.Series([1, 1, 1, 0])
    second = pd.Series([0, 0, 0, 0])
    assert close(mcnemar_exact(first, second), 0.25)
    assert mcnemar_exact(first, first) == 1.0


def test_summarize() -> None:
    """
    The method that makes more confirmed planets audible comes first,
    and false positives are counted separately.
    """
    rows = []
    for star, label, log_ok, lin_ok in [(1, "CONFIRMED", True, False),
                                        (2, "CONFIRMED", True, True),
                                        (3, "FALSE POSITIVE", False, True)]:
        for scaling, ok in [("log", log_ok), ("linear", lin_ok)]:
            rows.append({"star_id": star, "label": label,
                         "scaling": scaling, "range_semitones": 24.0,
                         "duration_s": 10.0, "drop_cents": 50.0,
                         "dip_ms": 200.0, "audible": ok})
    summary = summarize(pd.DataFrame(rows))
    assert list(summary["scaling"]) == ["log", "linear"]
    assert list(summary["confirmed_audible"]) == [1.0, 0.5]
    assert list(summary["false_positive_audible"]) == [0.0, 1.0]


def main() -> None:
    """
    Runs every test and prints a message when they all pass.
    """
    test_log_matches_sonify()
    test_linear_scaling()
    test_unknown_scaling()
    test_dip_ms()
    test_evaluate()
    test_cochrans_q()
    test_mcnemar_exact()
    test_summarize()
    print("All method_comparison tests passed")


if __name__ == "__main__":
    main()
