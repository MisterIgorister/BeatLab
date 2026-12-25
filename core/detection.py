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
# the signal is at rest when it is less than 3 x the noise above the resting level;
# 3 is the usual choice for noise (99.7 % of normally distributed noise is within 3 standard deviations)
REST_MARGIN = 3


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


def measure_rest(x, y, all_peaks, rest_time):
    """The usual resting level, the limit for "at rest" and the usual noise around every peak.

    all_peaks  all peaks, sorted, also the ones that the user left out.
    Returns three arrays with one number per peak: (usual_levels, limits, usual_noises).
    """
    levels, noises = [], []
    starts = [0] + list(all_peaks[:-1])  # where the space before every peak begins: at the peak before it
    for start, peak in zip(starts, all_peaks):
        foot = rough_foot(y, start + np.argmin(y[start:peak + 1]), peak)
        level, noise = rest_level_and_noise(x, y, start, foot, rest_time)
        levels.append(level)
        noises.append(noise)
    # the median of this space and of two spaces on each side: one space without rest can't change it much,
    # and it follows the signal when its level or its noise changes during the recording
    usual_levels = np.array([np.median(levels[max(i - 2, 0):i + 3]) for i in range(len(levels))])
    usual_noises = np.array([np.median(noises[max(i - 2, 0):i + 3]) for i in range(len(noises))])
    return usual_levels, usual_levels + REST_MARGIN * usual_noises, usual_noises


def find_beats(x, y, all_peaks, k, rest_time, glitches):
    """One beat for every peak that the user didn't leave out; returns a Beats, or None when there is no beat.

    glitches  indices of the peaks that the user left out. The program itself leaves out nothing.
    For every beat: threshold = resting level + k x noise. onset = last point at or below the threshold before
    the peak; end = first point back at or below it after the peak.
    cut_start  the signal was not at rest before the beat: its onset is the lowest point before the peak, and its
    height is measured from the usual resting level around it.
    cut_off  the signal didn't come back to rest after the beat: its end is the lowest point before the next peak.
    """
    usual_levels, limits, usual_noises = measure_rest(x, y, all_peaks, rest_time)
    onsets, peaks, ends, levels, cut_off, cut_start = [], [], [], [], [], []
    last = len(y) - 1  # the index of the last point

    for i, peak in enumerate(all_peaks):
        if peak in glitches:
            continue
        left = all_peaks[i - 1] if i > 0 else 0  # the peak before this one, or the first point
        right = all_peaks[i + 1] if i < len(all_peaks) - 1 else last  # the next peak, or the last point
        # argmin gives the position of the lowest value inside the slice; + left turns it into an index of y
        minimum = left + np.argmin(y[left:peak + 1])  # the lowest point before this beat
        next_minimum = peak + np.argmin(y[peak:right + 1])  # the lowest point after it

        # the resting level: measured just before this beat, when there are enough points at rest
        level, noise = usual_levels[i], usual_noises[i]
        at_rest = np.flatnonzero(y[left:peak + 1] <= limits[i])  # the points at rest before this beat
        if len(at_rest) >= MIN_REST_POINTS:
            first = left + at_rest[0]  # the tail of the beat before is not rest: start after it
            foot = rough_foot(y, minimum, peak)  # where the rest before this beat ends, roughly
            if foot - first + 1 >= MIN_REST_POINTS:
                level, noise = rest_level_and_noise(x, y, first, foot, rest_time)
        threshold = level + k * noise

        onset, end = minimum, next_minimum  # used when the start or the end is hidden
        if y[peak] > threshold:
            onset = find_onset(y, minimum, peak, threshold)
            end = find_end(y, peak, next_minimum, threshold)
        limit_after = limits[i + 1] if i < len(all_peaks) - 1 else limits[i]
        onsets.append(onset)
        peaks.append(peak)
        ends.append(end)
        levels.append(level)
        cut_start.append(len(at_rest) == 0)
        cut_off.append(y[next_minimum] > max(limit_after, threshold))

    if len(peaks) == 0:
        return None
    return Beats(onsets=np.array(onsets, dtype=int), peaks=np.array(peaks, dtype=int),
                  ends=np.array(ends, dtype=int), levels=np.array(levels, dtype=float),
                  follows_gap=find_gaps(all_peaks, peaks),
                  cut_off=np.array(cut_off, dtype=bool), cut_start=np.array(cut_start, dtype=bool))


def estimate_beats(x, y, prominence, k, rest_time, glitches):
    """Everything for the preview: returns (peaks, beats, message).

    glitches = the peaks that the user left out; peaks = the other peaks found with the prominence;
    beats = their beats (or None); message = a short text for the status bar.
    """
    # the glitches stay in this list: they tell where the space of the beat next to them ends
    all_peaks = np.union1d(find_beat_peaks(y, prominence), glitches).astype(int)
    peaks = np.setdiff1d(all_peaks, glitches)  # all peaks that are not in the list of glitches
    if peaks.size == 0:
        if len(glitches) > 0:
            return peaks, None, "All peaks are left out. Click on a red cross to include one again."
        return peaks, None, "No peaks were found. Try a smaller prominence."
    beats = find_beats(x, y, all_peaks, k, rest_time, glitches)
    message = f"{len(beats)} beats"
    if len(glitches) > 0:
        message += f", glitches: {len(glitches)}"
    return peaks, beats, message


def find_gaps(peaks, kept_peaks):
    """One True / False per kept beat: True when a left-out peak or a glitch is between this beat and the last one."""
    follows_gap = np.zeros(len(kept_peaks), dtype=bool)  # zeros as True / False: all False at the start
    for i in range(1, len(kept_peaks)):  # from 1: there is no beat before the first one
        previous, current = kept_peaks[i - 1], kept_peaks[i]
        left_out = peaks[(peaks > previous) & (peaks < current)]  # the peaks between the two beats
        follows_gap[i] = len(left_out) > 0  # True when there is at least one
    return follows_gap
