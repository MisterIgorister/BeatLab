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

def amplitude(y, beats):
    """The height of each beat: from its own resting level up to its peak."""
    return y[beats.peaks] - beats.levels


def rise_time(x, beats):
    """From the onset to the peak of each beat [s]."""
    return x[beats.peaks] - x[beats.onsets]


def fall_time(x, beats):
    """From the peak to the end of each beat [s]."""
    return x[beats.ends] - x[beats.peaks]


def duration(x, beats):
    """From the onset to the end of each beat [s]."""
    return x[beats.ends] - x[beats.onsets]


def area_under_curve(x, y, beats):
    """Area under each beat (trapezoid rule), from its onset to its end; measured down to its resting level.

    [onset:end + 1]: the + 1 takes the end point itself too.
    """
    # zip gives the onset, the end and the level of beat 1, then of beat 2, ...
    return np.array([trapezoid(y[onset:end + 1] - level, x[onset:end + 1])
                     for onset, end, level in zip(beats.onsets, beats.ends, beats.levels)])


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
    return np.append(beats.onsets[1:], len(y) - 1)

def relaxation_time(x, y, beats, fraction):
    """The time from each peak until the signal has fallen by this fraction of the amplitude [s].

    fraction = 0.5 gives T50, fraction = 0.9 gives T90. NaN when the signal doesn't fall that far.
    """
    heights = y[beats.peaks] - fraction * amplitude(y, beats)
    times = [time_after_peak(x, y, peak, last, height)
             for peak, last, height in zip(beats.peaks, last_points(y, beats), heights)]
    return np.array(times) - x[beats.peaks]

def fwhm(x, y, beats):
    """Full width at half maximum: how long each beat stays above half of its height [s]."""
    heights = beats.levels + 0.5 * amplitude(y, beats)
    starts = [time_before_peak(x, y, onset, peak, height)
              for onset, peak, height in zip(beats.onsets, beats.peaks, heights)]
    ends = [time_after_peak(x, y, peak, last, height)
            for peak, last, height in zip(beats.peaks, last_points(y, beats), heights)]
    return np.array(ends) - np.array(starts)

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


def frequency(x, beats):
    """Beat frequency [Hz]: number of intervals between onsets divided by the time from the first to the last onset.

    With only one beat there is no interval, so there is no frequency: NaN.
    """
    if len(beats) < 2:
        return np.nan
    return (len(beats) - 1) / (x[beats.onsets[-1]] - x[beats.onsets[0]])


def beat_range(beats, beat):
    """Indices of beat number `beat` (counted from 1), from its onset up to AND including its end."""
    return range(beats.onsets[beat - 1], beats.ends[beat - 1] + 1)