"""What is measured on the beats. No Qt: can be used and tested without any window.

Beat i goes from minima[i] to minima[i + 1], with maxima[i] in between; x = time [s], y = signal (nm or nN).
NumPy does each calculation for all beats at once: x[maxima] is the time of every maximum, x[minima[:-1]] the
time of every starting minimum, and so on.
"""
import numpy as np
from scipy.integrate import trapezoid

# column order of per_beat_metrics(); the windows build the column titles from it
METRICS = ["Amplitude", "Rise Time", "Fall Time", "Duration", "AUC", "Rise Slope", "Fall Slope"]
STATISTICS = ["Min", "Max", "Mean", "SD", "Median"]


def number_of_beats(minima):
    """Beats = spaces between neighbouring minima."""
    return len(minima) - 1


def amplitude(y, maxima):
    """The signal value at the maximum of each beat.

    NOTE (not changed, week 5 of the plan): this is the height above ZERO, not above the beat's own
    starting level. It is only right if the baseline removal brought the resting level exactly to 0.
    """
    return y[maxima]


def rise_time(x, minima, maxima):
    """From the starting minimum to the maximum of each beat [s]."""
    return x[maxima] - x[minima[:-1]]


def fall_time(x, minima, maxima):
    """From the maximum to the next minimum [s]."""
    return x[minima[1:]] - x[maxima]


def duration(x, minima):
    """From one minimum to the next [s]."""
    return x[minima[1:]] - x[minima[:-1]]


def area_under_curve(x, y, minima):
    """Area under each beat (trapezoid rule), from one minimum to the next.

    FIX 21: the slice [start:end] stopped one sample before the closing minimum, so the last small strip
    of every beat was missing from the area. [start:end + 1] includes it.
    NOTE (not changed, week 5): like the amplitude, the area is measured down to 0, not to the beat's baseline.
    """
    return np.array([trapezoid(y[start:end + 1], x[start:end + 1]) for start, end in zip(minima[:-1], minima[1:])])


def rise_slope(x, y, minima, maxima):
    """Mean rise slope: (signal at maximum - signal at minimum) / rise time."""
    return (y[maxima] - y[minima[:-1]]) / (x[maxima] - x[minima[:-1]])


def fall_slope(x, y, minima, maxima):
    """Mean fall slope: (signal at next minimum - signal at maximum) / fall time; negative."""
    return (y[minima[1:]] - y[maxima]) / (x[minima[1:]] - x[maxima])


def per_beat_metrics(x, y, minima, maxima):
    """A table with one row per beat and one column per METRICS entry (in that order)."""
    columns = [amplitude(y, maxima), rise_time(x, minima, maxima), fall_time(x, minima, maxima),
               duration(x, minima), area_under_curve(x, y, minima), rise_slope(x, y, minima, maxima),
               fall_slope(x, y, minima, maxima)]
    return np.column_stack(columns)


def summarise(values):
    """Min, max, mean, SD and median of some values (the order of STATISTICS).

    FIX 25: np.std() without ddof gives the POPULATION standard deviation (divides by n).
    Beats are a sample, so the usual SD divides by n - 1 (ddof=1). With only one value no SD exists: NaN.
    """
    sd = np.std(values, ddof=1) if len(values) > 1 else np.nan
    return [np.min(values), np.max(values), np.mean(values), sd, np.median(values)]


def summary_statistics(per_beat, y):
    """A table with one row per STATISTICS entry and 8 columns: the 7 metrics + every sample of the signal.

    FIX 24: there was an `elif i == 8:` branch here that could never run (i only goes from 0 to 7).
    """
    columns = [summarise(per_beat[:, i]) for i in range(per_beat.shape[1])]
    columns.append(summarise(y))                   # column 8 = the whole signal (see signal_header)
    return np.array(columns).T                     # .T: columns become rows -> 5 rows x 8 columns


def frequency(x, minima):
    """Beat frequency [Hz]: number of beats divided by the time from the first to the last minimum."""
    return number_of_beats(minima) / (x[minima[-1]] - x[minima[0]])


def beat_range(minima, beat):
    """Indices of beat number `beat` (counted from 1), from its first minimum up to AND including the next.

    FIX 19: the plot included the closing minimum (end + 1) but the exports stopped one point earlier,
    so the exported beat was not the same as the one on the screen.
    """
    return range(minima[beat - 1], minima[beat] + 1)
