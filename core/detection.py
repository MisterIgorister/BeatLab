"""Finding the beats: peaks, onsets and ends of the signal. No Qt: can be used and tested without any window.

One beat = onset -> peak -> end. The peaks are found first; the onset and the end are searched around each peak.
"""
import numpy as np
from scipy.signal import find_peaks

from core.models import Beats

# how long the cell rests before a beat [s], if nobody chooses another value;
# the resting level and the noise are measured there
REST_TIME = 0.3
# the level and the noise need some points; fewer than this would give a meaningless noise
MIN_REST_POINTS = 5


def find_beat_peaks(y, prominence, distance=5):
    """Indices of the peaks of the signal: every point that stands out by at least `prominence` from its surroundings.

    distance = the smallest number of points between two peaks.
    """
    peaks, _ = find_peaks(y, prominence=prominence, distance=distance)
    return peaks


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


def find_beats(x, y, peaks, k, rest_time):
    """The complete beats around the peaks; returns (beats, dropped).

    For every peak: the resting level and the noise are measured before its rise, and threshold = level + k x noise.
    onset = last point at or below the threshold before the peak; end = first point back at or below it after the peak.
    The onset is searched back to the previous kept peak (or the start of the recording), the end forward to the
    next peak (or the end of the recording).
    A peak is left out when its beat can't be measured: too little rest before it, the peak is not above the
    threshold (noise), or the recording ends before the signal falls back.
    beats  a Beats with the kept beats, or None when no beat was kept.
    dropped  a list of pairs (time of the peak [s], reason), one for every peak that was left out.
    """
    onsets, kept_peaks, ends, levels, dropped = [], [], [], [], []
    last = len(y) - 1  # the index of the last point
    for j, peak in enumerate(peaks):
        # the previous KEPT peak, or the first point: a left-out noise peak must not cut the rest before this beat
        left = kept_peaks[-1] if kept_peaks else 0
        right = peaks[j + 1] if j < len(peaks) - 1 else last  # the next peak, or the last point
        # argmin gives the position of the lowest value inside the slice; + left turns it into an index of y
        minimum = left + np.argmin(y[left:peak + 1])  # the lowest point before this beat
        next_minimum = peak + np.argmin(y[peak:right + 1])  # the lowest point after it
        foot = rough_foot(y, minimum, peak)  # where the rest before this beat ends, roughly

        if foot - left + 1 < MIN_REST_POINTS:  # not enough points before the rise to measure the rest
            if left == 0:  # the first beat: the recording starts during it
                dropped.append((x[peak], "the recording starts during the beat"))
            else:
                dropped.append((x[peak], "too little rest before the beat"))
            continue  # skip the rest of the loop and go to the next peak
        level, noise = rest_level_and_noise(x, y, left, foot, rest_time)
        threshold = level + k * noise
        if y[peak] <= threshold:
            dropped.append((x[peak], "the peak is not above the noise"))
            continue
        onset = find_onset(y, minimum, peak, threshold)
        end = find_end(y, peak, next_minimum, threshold)
        if y[end] > threshold and right == last:  # the last beat never comes back down
            dropped.append((x[peak], "the recording ends during the beat"))
            continue
        onsets.append(onset)
        kept_peaks.append(peak)
        ends.append(end)
        levels.append(level)  # the resting level just before this beat

    if len(kept_peaks) == 0:
        return None, dropped
    beats = Beats(onsets=np.array(onsets, dtype=int), peaks=np.array(kept_peaks, dtype=int),
                  ends=np.array(ends, dtype=int), levels=np.array(levels, dtype=float),
                  follows_gap=find_gaps(peaks, kept_peaks))
    return beats, dropped


def estimate_beats(x, y, prominence, k, rest_time):
    """Everything for the preview: returns (peaks, beats, dropped, message).

    peaks = all peaks found with the prominence; beats = the complete beats (or None); dropped = the left-out
    peaks with their reasons; message = a short text for the status bar.
    """
    peaks = find_beat_peaks(y, prominence)
    if peaks.size == 0:
        return peaks, None, [], "No peaks were found. Try a smaller prominence."
    beats, dropped = find_beats(x, y, peaks, k, rest_time)
    if beats is None:
        return peaks, None, dropped, "No complete beats were found. Try another prominence."
    message = f"{len(beats)} beats"
    if dropped:  # an empty list counts as False
        message += f", {len(dropped)} left out (first: {dropped[0][0]:.1f} s, {dropped[0][1]})"
        # sum counts the True values: how many intervals have a left-out peak inside
        message += f", intervals not used: {np.sum(beats.follows_gap)}"
    return peaks, beats, dropped, message


def find_gaps(peaks, kept_peaks):
    """One True / False per kept beat: True when a peak was left out between this beat and the one before it."""
    follows_gap = np.zeros(len(kept_peaks), dtype=bool)  # zeros as True / False: all False at the start
    for i in range(1, len(kept_peaks)):  # from 1: there is no beat before the first one
        previous, current = kept_peaks[i - 1], kept_peaks[i]
        left_out = peaks[(peaks > previous) & (peaks < current)]  # the peaks between the two beats
        follows_gap[i] = len(left_out) > 0  # True when there is at least one
    return follows_gap
