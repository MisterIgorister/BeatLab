"""Every value of the table "Per beat", checked in three independent ways:
A) ten points and a calculator, B) a triangle with known sides, C) a round, noisy beat against its exact formula."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from conftest import make_beats, smooth_beat, triangle
from core import detection, metrics

COLUMN = {name: i for i, name in enumerate(metrics.METRICS)}

# A) beat 1: (0,1) (1,5) (2,9) (4,5) (5,1); beat 2: (6,1) (7,13) (9,7) (11,1); resting level 1
BY_HAND = {
    "Amplitude": [8, 12],
    "Rise Time": [2, 1],
    "Fall Time": [3, 4],
    "Duration": [5, 5],
    "AUC": [2 + 6 + 12 + 2, 6 + 18 + 6],  # the trapezoids above the level
    "Rise Slope": [8 / 2, 12 / 1],
    "Fall Slope": [-8 / 3, -12 / 4],
    "T50": [2, 2],  # half of the height is 5 (at 4 s) and 7 (at 9 s)
    "T90": [2 + 3.2 / 4, 2 + 2 * 4.8 / 6],  # 10 % of the height is 1.8 and 2.2
    "FWHM": [4 - 1, 9 - 6.5],
}


@pytest.mark.parametrize("name", metrics.METRICS)
def test_a_calculator(name, by_hand):
    x, y, beats = by_hand
    assert metrics.per_beat_metrics(x, y, beats)[:, COLUMN[name]] == pytest.approx(BY_HAND[name])


# B) up 10 in 0.5 s, down in 1 s, standing on a level of 2
TRIANGLE = {"Amplitude": 10, "Rise Time": 0.5, "Fall Time": 1, "Duration": 1.5, "AUC": 10 * 1.5 / 2, "Rise Slope": 20,
            "Fall Slope": -10, "T50": 0.5, "T90": 0.9, "FWHM": 0.75}


@pytest.mark.parametrize("name", metrics.METRICS)
def test_b_triangle_with_detection(name):
    x = np.arange(0, 20, 0.01)
    y = 2 + sum(triangle(x, start) for start in (2, 6, 10, 14))
    beats = detection.estimate_beats(x, y, 3, 3, 0.3, ())[1]
    assert len(beats) == 4
    assert metrics.per_beat_metrics(x, y, beats)[:, COLUMN[name]] == pytest.approx(
        [TRIANGLE[name]] * 4, abs=0.011, rel=0.021)


# C) the exact values of the round beat; its start and end are where it is 3 x noise above the rest
NOISE = 0.1
LIMIT = 3 * NOISE
ROUND = lambda t: float(smooth_beat(np.array([t]), 0)[0])
START, END = brentq(lambda t: ROUND(t) - LIMIT, 1e-6, 0.4), brentq(lambda t: ROUND(t) - LIMIT, 0.4, 6)
crossing = lambda part, a, b: brentq(lambda t: ROUND(t) - part * 26, a, b)
EXACT = {
    "Amplitude": (26, 0.3), "Rise Time": (0.4 - START, 0.04), "Fall Time": (END - 0.4, 0.15),
    "Duration": (END - START, 0.15), "AUC": (quad(ROUND, START, END)[0], 0.3),
    "Rise Slope": ((26 - LIMIT) / (0.4 - START), 6), "Fall Slope": (-(26 - LIMIT) / (END - 0.4), 2),
    "T50": (crossing(0.5, 0.4, 3) - 0.4, 0.03), "T90": (crossing(0.1, 0.4, 5) - 0.4, 0.04),
    "FWHM": (crossing(0.5, 0.4, 3) - crossing(0.5, 1e-6, 0.4), 0.02),
}


@pytest.mark.parametrize("name", metrics.METRICS)
def test_c_round_noisy_beat(name):
    errors = []
    for seed in range(10):
        x = np.arange(0, 40, 0.02)
        y = 5 + sum(smooth_beat(x, start) for start in range(2, 38, 4))
        y += np.random.default_rng(seed).normal(0, NOISE, len(x))
        beats = detection.estimate_beats(x, y, 6, 3, 0.3, ())[1]
        assert len(beats) == 9
        errors.append(np.mean(metrics.per_beat_metrics(x, y, beats)[:, COLUMN[name]]))
    expected, tolerance = EXACT[name]
    assert np.mean(errors) == pytest.approx(expected, abs=tolerance)


# ---- what must NOT change the values
def test_values_do_not_depend_on_the_height_of_the_signal(by_hand):
    x, y, beats = by_hand
    lifted = make_beats(beats.onsets, beats.peaks, beats.ends, beats.levels + 100)
    assert metrics.per_beat_metrics(x, y + 100, lifted) == pytest.approx(metrics.per_beat_metrics(x, y, beats))


def test_amplitude_and_auc_are_measured_from_the_resting_level_not_from_the_onset():
    x, y = np.arange(5.0), np.array([3, 7, 12, 6, 2.0])
    beats = make_beats([0], [2], [4], [2])  # the onset is 1 higher than the resting level
    table = metrics.per_beat_metrics(x, y, beats)
    assert table[0, COLUMN["Amplitude"]] == 10
    assert table[0, COLUMN["AUC"]] == (1 + 5) / 2 + (5 + 10) / 2 + (10 + 4) / 2 + (4 + 0) / 2


def test_calibration_changes_only_heights(by_hand):
    x, y, beats = by_hand
    before, after = metrics.per_beat_metrics(x, y, beats), metrics.per_beat_metrics(x, y * 0.05, beats.scaled(0.05))
    for name in metrics.METRICS:
        factor = 0.05 if name in ("Amplitude", "AUC", "Rise Slope", "Fall Slope") else 1
        assert after[:, COLUMN[name]] == pytest.approx(before[:, COLUMN[name]] * factor)


# ---- hidden parts
@pytest.mark.parametrize("hidden, empty", [
    ("cut_off", {"Fall Time", "Duration", "AUC", "Fall Slope", "T50", "T90", "FWHM"}),
    ("cut_start", {"Rise Time", "Duration", "AUC", "Rise Slope", "FWHM"})])
def test_hidden_part_gives_empty_values_only_there(hidden, empty, by_hand):
    x, y, b = by_hand
    beats = make_beats(b.onsets, b.peaks, b.ends, b.levels, **{hidden: [True, False]})
    table = metrics.per_beat_metrics(x, y, beats)
    assert {name for name in metrics.METRICS if np.isnan(table[0, COLUMN[name]])} == empty
    assert not np.isnan(table[1]).any()  # the other beat keeps everything


def test_t90_is_empty_when_the_recording_ends_too_early():
    x, y = np.arange(6.0), np.array([0, 5, 10, 8, 6, 4.0])
    table = metrics.per_beat_metrics(x, y, make_beats([0], [2], [5], [0]))
    assert table[0, COLUMN["T50"]] == pytest.approx(2.5)
    assert np.isnan(table[0, COLUMN["T90"]])
