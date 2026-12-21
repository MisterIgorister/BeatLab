"""What is measured on the beats. No Qt: can be used and tested without any window.

Every function gets the beats as one Beats object (core/models.py): beats.onsets, beats.peaks and beats.ends
are arrays with one index per beat; x = time [s], y = signal (nm or nN).
NumPy does each calculation for all beats at once: x[beats.peaks] is the time of every peak,
x[beats.onsets] the time of every onset, and so on.
"""
import numpy as np
from scipy.integrate import trapezoid

# column order of per_beat_metrics(); the windows build the column titles from it
METRICS = ["Amplitude", "Rise Time", "Fall Time", "Duration", "AUC", "Rise Slope", "Fall Slope"]
STATISTICS = ["Min", "Max", "Mean", "SD", "Median"]

def amplitude(y, beats):
    """The signal value at the peak of each beat.

    This is the height above zero, not above the beat's own starting level (that comes in week 5).
    """
    return y[beats.peaks]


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
    """Area under each beat (trapezoid rule), from its onset to its end; measured down to zero.

    [onset:end + 1]: the + 1 takes the end point itself too.
    """
    # zip gives the pairs (onset of beat 1, end of beat 1), (onset of beat 2, end of beat 2), ...
    return np.array([trapezoid(y[onset:end + 1], x[onset:end + 1])
                     for onset, end in zip(beats.onsets, beats.ends)])


def rise_slope(x, y, beats):
    """Mean rise slope: (signal at peak - signal at onset) / rise time."""
    return (y[beats.peaks] - y[beats.onsets]) / rise_time(x, beats)


def fall_slope(x, y, beats):
    """Mean fall slope: (signal at end - signal at peak) / fall time; negative."""
    return (y[beats.ends] - y[beats.peaks]) / fall_time(x, beats)


def per_beat_metrics(x, y, beats):
    """A table with one row per beat and one column per METRICS entry (in that order)."""
    columns = [amplitude(y, beats), rise_time(x, beats), fall_time(x, beats), duration(x, beats),
               area_under_curve(x, y, beats), rise_slope(x, y, beats), fall_slope(x, y, beats)]
    return np.column_stack(columns)

def summarise(values):
    """Min, max, mean, SD and median of some values (the order of STATISTICS).
    """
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