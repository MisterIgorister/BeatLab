"""The tabs "Statistics" and "Intervals", the frequency and the possible outliers."""
import statistics

import numpy as np
import pytest

from conftest import make_beats
from core import metrics

VALUES = np.array([2, 4, 4, 5, 10], float)
EXPECTED = {"Min": 2, "Max": 10, "Mean": 5, "SD": np.sqrt((9 + 1 + 1 + 0 + 25) / 4), "Median": 4}


@pytest.mark.parametrize("name", metrics.STATISTICS)
def test_statistic_by_hand(name):
    assert metrics.summarise(VALUES)[metrics.STATISTICS.index(name)] == pytest.approx(EXPECTED[name])


@pytest.mark.parametrize("name, function", [("Min", min), ("Max", max), ("Mean", statistics.mean),
                                            ("SD", statistics.stdev), ("Median", statistics.median)])
def test_statistic_against_python(name, function):
    values = np.random.default_rng(1).normal(20, 5, 101)
    assert metrics.summarise(values)[metrics.STATISTICS.index(name)] == pytest.approx(function(values.tolist()))


@pytest.mark.parametrize("name", metrics.STATISTICS)
def test_statistic_leaves_out_empty_values(name):
    with_empty = np.insert(VALUES, [0, 3], np.nan)
    assert metrics.summarise(with_empty)[metrics.STATISTICS.index(name)] == pytest.approx(EXPECTED[name])


def test_one_beat_has_no_sd_and_no_beat_has_nothing():
    assert np.isnan(metrics.summarise(np.array([3.0]))[3])
    assert np.isnan(metrics.summarise(np.array([np.nan]))).all()


# ---- intervals: onsets at 0, 2, 5, 9, 11 s, so the intervals are 2, 3, 4, 2 s
X = np.arange(0, 20.0)


def beats_at(onsets, gaps=None):
    onsets = np.array(onsets)
    return make_beats(onsets, onsets + 1, onsets + 1, np.zeros(len(onsets)), gaps=gaps)


def all_of(beats):
    return np.ones(len(beats), dtype=bool)


def test_intervals_mean_sd_cv_rmssd_frequency_by_hand():
    beats = beats_at([0, 2, 5, 9, 11])
    first, values = metrics.beat_intervals(X, beats, all_of(beats))
    assert list(values) == [2, 3, 4, 2]
    sd = np.sqrt((0.75 ** 2 + 0.25 ** 2 + 1.25 ** 2 + 0.75 ** 2) / 3)
    rmssd = np.sqrt((1 + 1 + 4) / 3)
    assert metrics.interval_statistics(first, values) == pytest.approx([2.75, sd, 100 * sd / 2.75, rmssd])
    assert metrics.frequency(X, beats, all_of(beats)) == pytest.approx(1 / 2.75)


def test_regular_beats_have_no_variation():
    beats = beats_at([1, 5, 9, 13])
    first, values = metrics.beat_intervals(X, beats, all_of(beats))
    assert metrics.interval_statistics(first, values) == pytest.approx([4, 0, 0, 0])
    assert metrics.frequency(X, beats, all_of(beats)) == pytest.approx(0.25)


def test_interval_across_a_left_out_peak_is_not_used():
    beats = beats_at([0, 2, 5, 9, 11], gaps=[False, False, True, False, False])
    first, values = metrics.beat_intervals(X, beats, all_of(beats))
    assert (list(first), list(values)) == ([0, 2, 3], [2, 4, 2])
    # RMSSD: only 4 -> 2 follow each other, 2 -> 4 do not
    assert metrics.interval_statistics(first, values)[3] == pytest.approx(2)


def test_unticked_beat_removes_both_of_its_intervals():
    beats, included = beats_at([0, 2, 5, 9, 11]), np.array([True, True, False, True, True])
    first, values = metrics.beat_intervals(X, beats, included)
    assert (list(first), list(values)) == ([0, 3], [2, 2])
    assert np.isnan(metrics.interval_statistics(first, values)[3])


def test_too_few_beats_give_empty_values():
    for beats in (beats_at([3]), beats_at([3, 6], gaps=[False, True])):
        assert np.isnan(metrics.frequency(X, beats, all_of(beats)))


# ---- possible outliers
def table(amplitudes, falls=None):
    n = len(amplitudes)
    result = np.tile(np.array([10, .4, 1, 1.4, 8, 25, -10, .4, .9, .6]), (n, 1))
    result[:, 0] = amplitudes
    if falls is not None:
        result[:, 2] = falls
    return result


def test_outlier_is_found_and_others_are_not():
    marked = metrics.find_outliers(np.arange(0, 1, .02), table([10, 10.2, 9.9, 10.1, 4, 9.8]))
    assert np.argwhere(marked).tolist() == [[4, 0]]


def test_no_outliers_with_four_beats_or_small_differences():
    time = np.arange(0, 1, .02)
    assert not metrics.find_outliers(time, table([10, 10, 10, 2])).any()
    assert not metrics.find_outliers(time, table([10, 10, 10, 10, 10.9, 10])).any()  # only 9 % away


def test_outlier_is_found_next_to_empty_values_and_rounding_is_ignored():
    falls = [1, 1.02, np.nan, 0.98, 2.5, 1.0]
    assert np.argwhere(metrics.find_outliers(np.arange(0, 1, .02), table([10] * 6, falls))).tolist() == [[4, 2]]
    # at 5 points/s, 1.0 and 1.4 s are only two points apart
    assert not metrics.find_outliers(np.arange(0, 9, .2), table([10] * 6, [1, 1, 1, 1, 1.4, 1])).any()
