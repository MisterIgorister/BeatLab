"""The shapes of the data. No Qt: can be used and tested without any window.

Beats: where every beat starts (onset), where it is highest (peak), where it ends (end) and its resting level.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Beats:
    """The found beats. Beat i starts at onsets[i], is highest at peaks[i] and ends at ends[i].

    These three are NumPy arrays of indices into x_data / y_data. levels[i] is not an index: it is the height
    of the signal at rest just before beat i (nm or nN). follows_gap, cut_off and cut_start hold True / False.
    All arrays have the same length: one entry per beat.
    """
    onsets: np.ndarray
    peaks: np.ndarray
    ends: np.ndarray
    levels: np.ndarray
    follows_gap: np.ndarray  # True when a peak was left out just before this beat
    cut_off: np.ndarray  # True when the end is hidden: the next peak came before this beat was back at rest
    cut_start: np.ndarray  # True when the start is hidden: the peak before it was not back at rest yet

    def __len__(self):
        """The number of beats, so len(beats) works like len() of a list."""
        return len(self.peaks)

    def copy(self):
        """A new Beats with its own copies of the arrays.

        Without .copy() the new object would share the arrays with the old one,
        and a change in one would change the other too.
        """
        return Beats(self.onsets.copy(), self.peaks.copy(), self.ends.copy(), self.levels.copy(),
                     self.follows_gap.copy(), self.cut_off.copy(), self.cut_start.copy())

    def scaled(self, factor):
        """A new Beats for a signal that was multiplied by factor (calibration).

        The positions stay the same; only the levels are heights, so only they are multiplied.
        """
        return Beats(self.onsets.copy(), self.peaks.copy(), self.ends.copy(), self.levels * factor,
                     self.follows_gap.copy(), self.cut_off.copy(), self.cut_start.copy())

    def same_as(self, other):
        """True when the other Beats has the same onsets, peaks, ends and levels.

        `==` can't be used: for NumPy arrays it compares point by point and gives an array, not one True / False.
        """
        return (np.array_equal(self.onsets, other.onsets) and np.array_equal(self.peaks, other.peaks)
                and np.array_equal(self.ends, other.ends)
                and np.array_equal(self.follows_gap, other.follows_gap)
                and np.array_equal(self.cut_off, other.cut_off)
                and np.array_equal(self.cut_start, other.cut_start)
                # allclose: "almost equal", because decimal numbers can differ in the last digit
                and np.allclose(self.levels, other.levels))
