"""Finding the beats: minima and maxima of the signal. No Qt: can be used and tested without any window.

One beat = minimum -> maximum -> next minimum.
"""
import numpy as np
from scipy.signal import find_peaks


def find_extrema(y, prominence, distance=5):
    """Indices of the minima and the maxima of the signal; returns (minima, maxima).

    A maximum before the first minimum or after the last minimum is dropped, because a beat must start and end
    with a minimum. Either array can be empty.
    """
    # minima of the signal are the peaks of the upside-down signal
    minima, _ = find_peaks(-y, prominence=prominence, distance=distance)
    maxima, _ = find_peaks(y, prominence=prominence, distance=distance)

    # FIX 7: the check was `not (maxima.any() and minima.any())`. .any() asks "is any VALUE non-zero",
    # not "is the array non-empty", so a single extremum at index 0 counted as "nothing found". .size counts.
    if maxima.size == 0 or minima.size == 0:
        return minima, maxima

    if maxima[0] < minima[0]:
        maxima = maxima[1:]
    # FIX 8: if the only maximum was removed just above, maxima[-1] crashed with IndexError.
    if maxima.size and maxima[-1] > minima[-1]:
        maxima = maxima[:-1]
    return minima, maxima


def extrema_are_valid(minima, maxima):
    """True when the extrema form complete beats: at least one maximum, and one maximum less than minima.

    FIX 9: also requires at least one complete beat (2 minima + 1 maximum); with 1 minimum and 0 maxima the
    count check passed and the analysis window crashed.
    NOTE (not changed, week 5 of the plan): the count is checked, but not that minima and maxima really
    alternate (min, max, min, max ...). Two maxima between the same two minima can still slip through.
    """
    return maxima.size > 0 and maxima.size == minima.size - 1


def empty_indices():
    """An empty array of indices (no extrema found yet)."""
    return np.array([], dtype=int)

def suggest_prominence(y):
    """A good first guess for the prominence: 30 % of the height of the signal."""
    # we don't use min and max, because one wrong point could change them a lot
    low = np.percentile(y, 1)       # only 1 % of the points are lower than this
    high = np.percentile(y, 99)     # only 1 % of the points are higher than this
    return 0.3 * (high - low)