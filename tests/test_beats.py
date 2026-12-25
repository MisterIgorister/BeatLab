"""Finding the beats: peaks, onsets, ends, hidden parts and glitches."""
import numpy as np
import pytest

from conftest import smooth_beat, triangle
from core import detection, metrics

STARTS = np.arange(2, 38, 4.0)


def recording(fs=50, starts=STARTS, noise=0.3, seed=0, extra=(), drift=0):
    x = np.arange(0, 40, 1 / fs)
    y = 5 + sum(smooth_beat(x, s) for s in starts) + sum(smooth_beat(x, s, h) for s, h in extra) + drift * x
    return x, y + np.random.default_rng(seed).normal(0, noise, len(x))


def find(x, y, glitches=(), prominence=6, k=3, rest=0.3):
    return detection.estimate_beats(x, y, prominence, k, rest, glitches)[1]


def nearest(x, beats, time):
    return int(np.argmin(np.abs(x[beats.peaks] - time)))


@pytest.mark.parametrize("fs", [4, 5, 20, 50, 200])
def test_every_beat_is_found_at_the_right_time(fs):
    for seed in range(5):
        x, y = recording(fs, seed=seed)
        beats = find(x, y)
        assert len(beats) == len(STARTS)
        assert np.abs(x[beats.peaks] - (STARTS + 0.4)).max() <= 0.1 + 1 / fs
        assert np.abs(x[beats.onsets] - STARTS).max() <= 0.12 + 1 / fs


@pytest.mark.parametrize("k", [0, 3, 6])
def test_order_onset_peak_end(k):
    x, y = recording(extra=[(15.1, 20)], drift=0.1)
    beats = find(x, y, k=k)
    assert (beats.onsets < beats.peaks).all() and (beats.peaks < beats.ends).all()
    assert (beats.ends[:-1] <= beats.onsets[1:]).all()


def test_bigger_k_means_later_onset_and_earlier_end():
    x, y = recording()
    low, high = find(x, y, k=1), find(x, y, k=8)
    assert (high.onsets >= low.onsets).all() and (high.ends <= low.ends).all()


def test_prominence_decides_what_is_a_beat():
    x, y = recording(starts=[2, 10, 18], extra=[(6, 5), (14, 5)])
    assert [len(find(x, y, prominence=p)) for p in (3, 10)] == [5, 3]
    assert detection.estimate_beats(x, y, 500, 3, 0.3, ())[1] is None


def test_suggested_prominence_finds_all_beats():
    x, y = recording()
    assert len(find(x, y, prominence=detection.suggest_prominence(y))) == len(STARTS)


# ---- two peaks that touch: the second one starts 1.1 s after the first
def test_touching_beats_are_both_kept_with_hidden_parts():
    x, y = recording(extra=[(15.1, 20)])
    beats = find(x, y)
    first, second = nearest(x, beats, 14.4), nearest(x, beats, 15.5)
    assert len(beats) == len(STARTS) + 1
    assert np.flatnonzero(beats.cut_off).tolist() == [first]
    assert np.flatnonzero(beats.cut_start).tolist() == [second]
    assert x[beats.onsets[second]] == pytest.approx(15.1, abs=0.1)


@pytest.mark.parametrize("fs, period", [(5, 4), (5, 3), (50, 4), (50, 1.8)])
def test_normal_beats_have_no_hidden_parts(fs, period):
    for seed in range(5):
        x, y = recording(fs, np.arange(2, 37, period), seed=seed)
        beats = find(x, y)
        assert not (beats.cut_off | beats.cut_start).any()


def test_beats_cut_by_the_start_and_the_end_of_the_recording():
    x, y = recording(starts=[-0.2, 5, 10, 15, 20, 25, 30, 39.3])
    beats = find(x, y)
    assert len(beats) == 8
    assert beats.cut_start[0] and beats.cut_off[-1]
    assert not beats.cut_start[1:].any() and not beats.cut_off[:-1].any()


# ---- glitches
@pytest.mark.parametrize("extra", [[], [(15.1, 20)], [(12.9, 20)]])
def test_leaving_out_a_peak_removes_only_this_peak(extra):
    x, y = recording(extra=extra)
    everything = find(x, y).peaks
    for peak in everything:
        assert find(x, y, (int(peak),)).peaks.tolist() == [p for p in everything if p != peak]


def test_glitch_ends_the_beat_before_it_and_its_interval_is_not_used():
    x, y = recording(extra=[(15.1, 20)])
    beats = find(x, y)
    glitch = int(beats.peaks[nearest(x, beats, 15.5)])
    after = find(x, y, (glitch,))
    first = nearest(x, after, 14.4)
    assert after.ends[first] < glitch and after.cut_off[first]
    assert np.flatnonzero(after.follows_gap).tolist() == [first + 1]


def test_glitch_after_the_rest_changes_no_value_of_other_beats():
    x, y = recording(extra=[(16.5, 20)])
    beats = find(x, y)
    second = nearest(x, beats, 16.9)
    after = metrics.per_beat_metrics(x, y, find(x, y, (int(beats.peaks[second]),)))
    before = np.delete(metrics.per_beat_metrics(x, y, beats), second, axis=0)
    assert after == pytest.approx(before)


def test_t90_never_runs_through_a_glitch():
    """With strong noise, a beat can count as finished before it has fallen by 90 %; the glitch comes right after."""
    wrong = []
    for seed in range(40):
        x, y = recording(noise=1.2, extra=[(15.6, 20)], seed=seed)
        beats = find(x, y, prominence=9)
        glitch = beats.peaks[nearest(x, beats, 16.0)]
        after = find(x, y, (int(glitch),), prominence=9)
        first = nearest(x, after, 14.4)
        t90 = metrics.relaxation_time(x, y, after, 0.9)[first]
        if x[after.peaks[first]] + t90 > x[glitch]:
            wrong.append((seed, round(float(t90), 2)))
    assert wrong == []


def test_t90_never_runs_through_a_glitch_in_slow_recordings():
    for seed in range(150):
        x, y = recording(fs=5, noise=0.8, extra=[(15.6, 20)], seed=seed)
        beats = find(x, y, prominence=5)
        glitch = beats.peaks[nearest(x, beats, 16.0)]
        after = find(x, y, (int(glitch),), prominence=5)
        first = nearest(x, after, 14.4)
        t90 = metrics.relaxation_time(x, y, after, 0.9)[first]
        assert np.isnan(t90) or x[after.peaks[first]] + t90 <= x[glitch], seed


def test_no_beat_is_left():
    x, y = recording(starts=[5])
    peak = int(find(x, y).peaks[0])
    assert detection.estimate_beats(x, y, 6, 3, 0.3, (peak,))[1] is None


def test_uneven_time_steps():
    x = np.sort(np.random.default_rng(4).uniform(0, 40, 2000))
    y = sum(triangle(x, s) for s in STARTS)
    values = metrics.per_beat_metrics(x, y, find(x, y, prominence=3))
    assert values[:, :5] == pytest.approx(np.tile([10, 0.5, 1, 1.5, 7.5], (len(STARTS), 1)), abs=0.35)
