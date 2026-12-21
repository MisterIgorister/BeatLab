"""The shapes of the data. No Qt: can be used and tested without any window.

Beats: where every beat starts (onset), where it is highest (peak) and where it ends (end).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Beats:
    """The found beats. Beat i starts at onsets[i], is highest at peaks[i] and ends at ends[i].

    All three are NumPy arrays of indices into x_data / y_data, and all three have the same length:
    one number per beat.
    """
    onsets: np.ndarray
    peaks: np.ndarray
    ends: np.ndarray

    def __len__(self):
        """The number of beats, so len(beats) works like len() of a list."""
        return len(self.peaks)

    def copy(self):
        """A new Beats with its own copies of the arrays.

        Without .copy() the new object would share the arrays with the old one,
        and a change in one would change the other too.
        """
        return Beats(self.onsets.copy(), self.peaks.copy(), self.ends.copy())

    @classmethod
    def from_extrema(cls, minima, maxima):
        """Make the beats from the minima and maxima of find_extrema().

        Beat i: starts at minimum i, peak at maximum i, ends at minimum i + 1.
        So the onsets are all minima except the last one, and the ends are all minima except the first one.
        """
        return cls(onsets=minima[:-1].copy(), peaks=maxima.copy(), ends=minima[1:].copy())