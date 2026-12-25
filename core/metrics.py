"""What is measured on the beats. No Qt: can be used and tested without any window.

Every function gets the beats as one Beats object (core/models.py): beats.onsets, beats.peaks and beats.ends
are arrays with one index per beat, beats.levels has the resting level before every beat;
x = time [s], y = signal (nm or nN).
NumPy does each calculation for all beats at once: x[beats.peaks] is the time of every peak,
x[beats.onsets] the time of every onset, and so on.
"""
import numpy as np
from scipy.integrate import trapezoid

# column order of per_beat_metrics(); the windows build the column titles from it
METRICS = ["Amplitude", "Rise Time", "Fall Time", "Duration", "AUC", "Rise Slope", "Fall Slope",
           "T50", "T90", "FWHM"]
STATISTICS = ["Min", "Max", "Mean", "SD", "Median"]
INTERVAL_STATISTICS = ["Mean [s]", "SD [s]", "CV [%]", "RMSSD [s]"]

# possible outliers: beats that are very different from the other beats of the same recording
OUTLIER_METRICS = ["Amplitude", "Rise Time", "Fall Time", "Duration"]  # only these are checked
MIN_BEATS_FOR_OUTLIERS = 5  # with fewer beats we can't say what is normal
OUTLIER_LIMIT = 3.5  # how many "normal differences" away from the median is too far
MIN_DIFFERENCE = 0.1  # and at least 10 % away from the median
MIN_POINTS = 2.5  # and, for times, more than two points of the recording

def amplitude(y, beats):
    """The height of each beat: from its own resting level up to its peak."""
    return y[beats.peaks] - beats.levels


def rise_time(x, beats):
    """From the onset to the peak of each beat [s]; NaN when the start is hidden."""
    return np.where(beats.cut_start, np.nan, x[beats.peaks] - x[beats.onsets])


def fall_time(x, beats):
    """From the peak to the end of each beat [s]; NaN for a beat that was cut off."""
    # where(condition, a, b): takes a where the condition is True, and b where it is False
    return np.where(beats.cut_off, np.nan, x[beats.ends] - x[beats.peaks])


def duration(x, beats):
    """From the onset to the end of each beat [s]; NaN when the start or the end is hidden."""
    return np.where(beats.cut_off | beats.cut_start, np.nan, x[beats.ends] - x[beats.onsets])  # | means "or"


def area_under_curve(x, y, beats):
    """Area under each beat (trapezoid rule), from its onset to its end; measured down to its resting level.

    [onset:end + 1]: the + 1 takes the end point itself too. NaN when the start or the end is hidden.
    """
    # zip gives the onset, the end and the level of beat 1, then of beat 2, ...
    areas = np.array([trapezoid(y[onset:end + 1] - level, x[onset:end + 1])
                      for onset, end, level in zip(beats.onsets, beats.ends, beats.levels)])
    return np.where(beats.cut_off | beats.cut_start, np.nan, areas)


def rise_slope(x, y, beats):
    """Mean rise slope: (signal at peak - signal at onset) / rise time."""
    return (y[beats.peaks] - y[beats.onsets]) / rise_time(x, beats)


def fall_slope(x, y, beats):
    """Mean fall slope: (signal at end - signal at peak) / fall time; negative."""
    return (y[beats.ends] - y[beats.peaks]) / fall_time(x, beats)

def time_between(x, y, i, height):
    """The time when the straight line from point i to point i + 1 passes the given height."""
    part = (height - y[i]) / (y[i + 1] - y[i])  # how far along the line: 0 = at point i, 1 = at point i + 1
    return x[i] + part * (x[i + 1] - x[i])

def time_before_peak(x, y, onset, peak, height):
    """The time when the signal rises through the given height; NaN if it was never that low after the onset."""
    i = peak
    while i > onset and y[i] > height:  # walk back while we are still above the height
        i -= 1
    if y[i] > height:  # we came to the onset and are still too high
        return np.nan
    return time_between(x, y, i, height)  # point i is below the height, point i + 1 is above it

def time_after_peak(x, y, peak, last, height):
    """The time when the signal falls through the given height; NaN if it never does before the point `last`."""
    i = peak
    while i < last and y[i] > height:  # walk forward while we are still above the height
        i += 1
    if y[i] > height:  # we came to the last point and are still too high
        return np.nan
    return time_between(x, y, i - 1, height)  # point i - 1 is above the height, point i is below it

def last_points(y, beats):
    """How far we may search after each peak: to the onset of the next beat, or to the end of the recording."""
    last = np.append(beats.onsets[1:], len(y) - 1)
    # a left-out peak stands between this beat and the next one: search only to the end of this beat, so we
    # don't walk through that peak
    peak_after = np.append(beats.follows_gap[1:], False)  # the last beat has no next beat
    return np.where(peak_after, beats.ends, last)

def relaxation_time(x, y, beats, fraction):
    """The time from each peak until the signal has fallen by this fraction of the amplitude [s].

    fraction = 0.5 gives T50, fraction = 0.9 gives T90. NaN when the signal doesn't fall that far
    or when the beat was cut off.
    """
    heights = y[beats.peaks] - fraction * amplitude(y, beats)
    times = [time_after_peak(x, y, peak, last, height)
             for peak, last, height in zip(beats.peaks, last_points(y, beats), heights)]
    return np.where(beats.cut_off, np.nan, np.array(times) - x[beats.peaks])

def fwhm(x, y, beats):
    """Full width at half maximum: how long each beat stays above half of its height [s].

    NaN when the start or the end is hidden.
    """
    heights = beats.levels + 0.5 * amplitude(y, beats)
    starts = [time_before_peak(x, y, onset, peak, height)
              for onset, peak, height in zip(beats.onsets, beats.peaks, heights)]
    ends = [time_after_peak(x, y, peak, last, height)
            for peak, last, height in zip(beats.peaks, last_points(y, beats), heights)]
    return np.where(beats.cut_off | beats.cut_start, np.nan, np.array(ends) - np.array(starts))

def per_beat_metrics(x, y, beats):
    """A table with one row per beat and one column per METRICS entry (in that order)."""
    columns = [amplitude(y, beats), rise_time(x, beats), fall_time(x, beats), duration(x, beats),
               area_under_curve(x, y, beats), rise_slope(x, y, beats), fall_slope(x, y, beats),
               relaxation_time(x, y, beats, 0.5), relaxation_time(x, y, beats, 0.9), fwhm(x, y, beats)]
    return np.column_stack(columns)

def summarise(values):
    """Min, max, mean, SD and median of some values (the order of STATISTICS); NaN values are left out."""
    values = values[~np.isnan(values)]  # ~ means "not": keep only the values that are not NaN
    if len(values) == 0:  # nothing left: five times NaN
        return [np.nan] * len(STATISTICS)
    sd = np.std(values, ddof=1) if len(values) > 1 else np.nan
    return [np.min(values), np.max(values), np.mean(values), sd, np.median(values)]


def summary_statistics(per_beat, y):
    """A table with one row per STATISTICS entry and 8 columns: the 7 metrics + every sample of the signal.
    """
    columns = [summarise(per_beat[:, i]) for i in range(per_beat.shape[1])]
    columns.append(summarise(y))                   # column 8 = the whole signal (see signal_header)
    return np.array(columns).T                     # .T: columns become rows -> 5 rows x 8 columns

def find_outliers(x, per_beat):
    """Which numbers in the table of per_beat_metrics() are very different from the other beats?

    Returns a table of the same size with True / False. It only marks numbers, it removes nothing.
    """
    outliers = np.zeros(per_beat.shape, dtype=bool)  # zeros as bool: everything False
    if len(per_beat) < MIN_BEATS_FOR_OUTLIERS:
        return outliers

    step = np.median(np.diff(x))  # the usual time between two points of the recording
    for name in OUTLIER_METRICS:
        column = METRICS.index(name)
        values = per_beat[:, column]  # this metric of all beats
        median = np.nanmedian(values)  # nanmedian: the median without the NaN values
        distances = np.abs(values - median)  # how far every beat is from the median
        # the median distance (MAD); 1.4826 * MAD is about the SD, but one odd beat can't make it big
        normal_difference = 1.4826 * np.nanmedian(distances)

        too_far = distances > OUTLIER_LIMIT * normal_difference
        big_enough = distances > MIN_DIFFERENCE * abs(median)
        if name != "Amplitude":  # a time: a difference of one or two points is only rounding
            big_enough = big_enough & (distances > MIN_POINTS * step)
        outliers[:, column] = too_far & big_enough  # both must be True
    return outliers

def beat_intervals(x, beats, included):
    """The times between the onsets of neighbouring beats [s]; both beats of an interval must be included.

    included  one True / False per beat.
    Returns two arrays: the index of the first beat of every interval, and the intervals themselves.
    """
    values = np.diff(x[beats.onsets])  # diff: every onset time minus the one before it
    both_included = included[:-1] & included[1:]  # beat 1 and 2, beat 2 and 3, ...; & means "and"
    no_gap = ~beats.follows_gap[1:]  # ~ means "not": True when no beat was missed before beat 2, 3, ...
    usable = both_included & no_gap
    first_beats = np.flatnonzero(usable)  # the positions of all True values
    return first_beats, values[usable]


def interval_statistics(first_beats, values):
    """Mean [s], SD [s], CV [%] and RMSSD [s] of the intervals (the order of INTERVAL_STATISTICS).

    A number that can't be calculated, because there are too few intervals, is NaN.
    """
    mean = np.mean(values) if len(values) > 0 else np.nan
    sd = np.std(values, ddof=1) if len(values) > 1 else np.nan
    cv = 100 * sd / mean  # the SD in percent of the mean

    # RMSSD: compare every interval with the next one
    differences = np.diff(values)
    # intervals 1-2 and 2-3 follow each other: their first beats differ by exactly 1
    follow_each_other = np.diff(first_beats) == 1
    differences = differences[follow_each_other]
    rmssd = np.sqrt(np.mean(differences ** 2)) if len(differences) > 0 else np.nan
    return [mean, sd, cv, rmssd]


def frequency(x, beats, included):
    """Beat frequency [Hz]: 1 divided by the mean interval; NaN when there is no interval."""
    first_beats, values = beat_intervals(x, beats, included)
    if len(values) == 0:
        return np.nan
    return 1 / np.mean(values)


def beat_range(beats, beat):
    """Indices of beat number `beat` (counted from 1), from its onset up to AND including its end."""
    return range(beats.onsets[beat - 1], beats.ends[beat - 1] + 1)