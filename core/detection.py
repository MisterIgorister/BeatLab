"""Finding the beats: minima, maxima and onsets of the signal. No Qt: can be used and tested without any window.

One beat = onset -> maximum (peak) -> end.
"""
import numpy as np
from scipy.signal import find_peaks

from core.models import Beats

# how long the cell rests before a beat [s], if nobody chooses another value;
# the resting level and the noise are measured there
REST_TIME = 0.3
# the level and the noise need some points; fewer than this would give a meaningless noise
MIN_REST_POINTS = 5


def find_extrema(y, prominence, distance=5):
    """Indices of the minima and the maxima of the signal; returns (minima, maxima).

    A maximum before the first minimum or after the last minimum is dropped, because a beat must start and end
    with a minimum. Either array can be empty.
    """
    # minima of the signal are the peaks of the upside-down signal
    minima, _ = find_peaks(-y, prominence=prominence, distance=distance)
    maxima, _ = find_peaks(y, prominence=prominence, distance=distance)

    # not "is the array non-empty", so a single extremum at index 0 counted as "nothing found". .size counts.
    if maxima.size == 0 or minima.size == 0:
        return minima, maxima

    if maxima[0] < minima[0]:
        maxima = maxima[1:]
    if maxima.size and maxima[-1] > minima[-1]:
        maxima = maxima[:-1]
    return minima, maxima


def extrema_are_valid(minima, maxima):
    """True when the extrema form complete beats: at least one maximum, and one maximum less than minima.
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


def rough_foot(y, minimum, peak):
    """A first, rough guess of where the rise of a beat starts: the last point below 10 % of its height.

    The height is measured from the minimum to the peak. The guess only tells where the rest before the
    beat ends; the real onset is found later with the resting level and the noise.
    """
    rough_threshold = y[minimum] + 0.1 * (y[peak] - y[minimum])
    i = peak
    # move one point back as long as this point is still above 10 % of the height
    while i > minimum and y[i] > rough_threshold:
        i -= 1
    return i


def rest_level_and_noise(x, y, start, foot, rest_time):
    """The resting level and the size of the noise just before a beat; returns (level, noise).

    The points used: the last rest_time seconds up to the rough foot of the rise (from rough_foot), at least
    MIN_REST_POINTS points, but not before `start` (the peak of the previous beat). level = median of these
    points. noise = how far the points are from the level, as a standard deviation (1.4826 x the median
    distance). The median is used, not the mean, so a few odd points don't change the result much.
    """
    # searchsorted: the index of the first point whose time is >= the time rest_time before the foot
    first = np.searchsorted(x, x[foot] - rest_time)
    # a short rest_time on a slowly sampled recording can hold only 1 or 2 points: take at least MIN_REST_POINTS
    first = min(first, foot - MIN_REST_POINTS + 1)
    first = max(first, start)  # don't reach back into the previous beat (and never before point 0)
    rest = y[first:foot + 1]  # + 1: the foot itself is included
    level = np.median(rest)
    noise = 1.4826 * np.median(np.abs(rest - level))
    return level, noise


def find_onset(y, minimum, peak, threshold):
    """The onset of one beat: walk back from the peak while the signal is still above the threshold.

    Returns the last point at or below the threshold before the rise: the foot of the rising edge.
    (Not the first point above it: when the rise takes only one or two points, that point can be
    halfway up the edge.) The walk stops at the beat's minimum, so the onset is never earlier than the minimum.
    """
    i = peak
    # move one point back as long as this point is still above the threshold
    while i > minimum and y[i] > threshold:
        i -= 1
    return i


def find_end(y, peak, next_minimum, threshold):
    """The end of one beat: walk forward from the peak until the signal is back at or below the threshold.

    Returns the first point after the peak that is not above the threshold. The walk stops at the next
    minimum, so the end is never later than the next minimum.
    """
    i = peak
    # move one point forward as long as this point is still above the threshold
    while i < next_minimum and y[i] > threshold:
        i += 1
    return i


def find_beats(x, y, minima, maxima, k, rest_time=REST_TIME):
    """The beats with their onsets and ends, both found with the threshold (resting level + k x noise).

    onset = last point at or below the threshold before the peak; end = first point back at or below it after the peak.
    minima, maxima  from find_extrema(); beat i lies between minima[i] and minima[i + 1], with its peak at maxima[i].
    k  how many times the noise the signal must rise above the resting level; bigger k = later onset, earlier end.
    rest_time  how many seconds before the rise are used for the resting level and the noise.
    If the peak is not above the threshold, the minima stay the onset and the end.
    """
    onsets = []
    ends = []
    for i in range(len(maxima)):
        minimum = minima[i]  # the lowest point before this beat
        next_minimum = minima[i + 1]  # the lowest point after this beat
        peak = maxima[i]
        start = maxima[i - 1] if i > 0 else 0  # the peak of the previous beat, or the start of the signal
        foot = rough_foot(y, minimum, peak)  # where the rest before this beat ends, roughly
        level, noise = rest_level_and_noise(x, y, start, foot, rest_time)
        threshold = level + k * noise
        if threshold < y[peak]:
            onset = find_onset(y, minimum, peak, threshold)
            end = find_end(y, peak, next_minimum, threshold)
        else:  # the peak is not even above the threshold (a very noisy or very small beat): keep the minima
            onset = minimum
            end = next_minimum
        onsets.append(onset)
        ends.append(end)
    return Beats(onsets=np.array(onsets, dtype=int), peaks=maxima.copy(), ends=np.array(ends, dtype=int))

def estimate_beats(x, y, prominence, k, rest_time):
    """Everything for the preview: returns (minima, maxima, beats, message).

    beats is None when the extrema don't form complete beats; message then says why (otherwise it is "").
    """
    minima, maxima = find_extrema(y, prominence)
    if maxima.size == 0 or minima.size == 0:
        return minima, maxima, None, "No extrema were found. Try a smaller prominence."
    if not extrema_are_valid(minima, maxima):
        return minima, maxima, None, "Not an appropriate number of extrema. Try another prominence."
    return minima, maxima, find_beats(x, y, minima, maxima, k, rest_time), ""