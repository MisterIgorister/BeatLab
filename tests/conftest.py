"""Shared helpers for all tests: made-up recordings whose true values are known."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # windows are tested without a screen
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # so "import core" works

import numpy as np
import pytest

from core.models import Beats


def triangle(x, start, height=10.0, rise=0.5, fall=1.0):
    """One beat that goes straight up and straight down: every value can be calculated by hand."""
    return np.interp(x, [start, start + rise, start + rise + fall], [0, height, 0], left=0, right=0)


def smooth_beat(x, start, height=26.0):
    """One beat with a round top, similar to a real contraction; highest 0.4 s after its start."""
    u = np.clip((x - start) / 0.5, 0, None)
    return height * (u / 0.8) ** 2 * np.exp(-2.5 * (u - 0.8))


def make_beats(onsets, peaks, ends, levels, gaps=None, cut_off=None, cut_start=None):
    """A Beats object made by hand, so the statistics are tested without the beat detection."""
    n = len(peaks)
    no = np.zeros(n, dtype=bool)
    return Beats(onsets=np.array(onsets), peaks=np.array(peaks), ends=np.array(ends),
                 levels=np.array(levels, float),
                 follows_gap=no if gaps is None else np.array(gaps),
                 cut_off=no if cut_off is None else np.array(cut_off),
                 cut_start=no if cut_start is None else np.array(cut_start))


@pytest.fixture
def by_hand():
    """Two small beats with uneven time steps; the expected values are in test_statistics.py."""
    x = np.array([0, 1, 2, 4, 5, 6, 7, 9, 11, 12], float)
    y = np.array([1, 5, 9, 5, 1, 1, 13, 7, 1, 1], float)
    return x, y, make_beats(onsets=[0, 5], peaks=[2, 6], ends=[4, 8], levels=[1, 1])
