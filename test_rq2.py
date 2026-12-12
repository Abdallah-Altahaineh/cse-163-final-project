"""
Tests for rq2_radius.py on tiny hand-made inputs with known answers.
"""

import os
import tempfile

import pandas as pd

import rq2_radius as rq2


def method_row(star, dip_ms, audible, scaling="log", semitones=48,
               duration=20, label="CONFIRMED", drop=50.0):
    """One row shaped like output/method_comparison.csv."""
    return {"star_id": star, "label": label, "scaling": scaling,
            "range_semitones": semitones, "duration_s": duration,
            "drop_cents": drop, "dip_ms": dip_ms, "audible": audible}


def test_load_best_method(tmp_path):
    """Only log / 48 semitones / 20 s rows are kept; audible is bool."""
    rows = [method_row(1, 200, True), method_row(2, 50, False),
            method_row(1, 200, True, scaling="linear"),
            method_row(1, 200, True, semitones=24),
            method_row(1, 100, True, duration=10)]
    path = os.path.join(tmp_path, "mc.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    best = rq2.load_best_method(path)
    assert len(best) == 2
    assert best["audible"].dtype == bool
    assert list(best["audible"]) == [True, False]


def test_match_kois():
    """A star with two KOIs is matched to the one whose duty cycle fits."""
    # KOI A: 2.4 h / 10 d -> duty 0.01 -> 200 ms in a 20 s clip
    # KOI B: 2.4 h / 100 d -> duty 0.001 -> 20 ms
    koi = pd.DataFrame({"kepid": [7, 7], "kepoi_name": ["A", "B"],
                        "koi_prad": [1.0, 2.0],
                        "koi_period": [10.0, 100.0],
                        "koi_duration": [2.4, 2.4]})
    best = pd.DataFrame([method_row(7, 20.0, False)])
    matched = rq2.match_kois(best, koi)
    assert len(matched) == 1
    assert matched["kepoi_name"].iloc[0] == "B"
    assert abs(matched["duty_cycle"].iloc[0] - 0.001) < 1e-12


def test_best_single_cutoff():
    """Finds a perfect cutoff when one exists, in the right direction."""
    acc, cut, direction = rq2.best_single_cutoff([1, 2, 3, 10, 20],
                                                 [True, True, True,
                                                  False, False])
    assert acc == 1.0 and cut == 3 and direction == "below"
    acc, cut, direction = rq2.best_single_cutoff([1, 2, 3], [False, True,
                                                             True])
    assert acc == 1.0 and cut == 2 and direction == "above"
    # No values separate the classes: best is 2 of 3 correct
    acc, _, _ = rq2.best_single_cutoff([1, 1, 1], [True, False, True])
    assert abs(acc - 2 / 3) < 1e-12


def test_audibility_by_radius():
    """Counts per radius bin match hand counts (left-inclusive bins)."""
    planets = pd.DataFrame({"koi_prad": [0.8, 1.0, 1.2, 2.5, 3.0],
                            "audible": [True, True, False, True, False]})
    table = rq2.audibility_by_radius(planets).set_index("radius_bin")
    assert table.loc["<1", "total"] == 1
    assert table.loc["1-1.5", "audible"] == 1
    assert table.loc["1-1.5", "total"] == 2
    assert table.loc[">3", "rate"] == 0
    assert table.loc["1.5-2", "total"] == 0


def main():
    with tempfile.TemporaryDirectory() as tmp_path:
        test_load_best_method(tmp_path)
    test_match_kois()
    test_best_single_cutoff()
    test_audibility_by_radius()
    print("All RQ2 tests passed")


if __name__ == "__main__":
    main()
