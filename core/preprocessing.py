"""Signal processing steps. Every function takes a signal and returns a NEW one; nothing is changed in place.
No Qt: can be used and tested without any window."""
import numpy as np
from peakutils import baseline
from scipy.signal import savgol_filter

def normalise_to_zero(y):
    """The signal shifted down so that its lowest point is 0."""
    return y - np.min(y)


def polynomial_baseline(y, order):
    """The background of the signal: a polynomial of the given order fitted by peakutils (not yet subtracted)."""
    return baseline(y, deg=order)


def savitzky_golay(y, window_length, poly_order):
    """The signal smoothed with a Savitzky-Golay filter.

    Raises ValueError with a message for the user when the values cannot be used.
    """
    # the window needs a middle point, so its length must be odd (3, 5, 7...)
    # % gives the remainder of a division: an even number divided by 2 leaves 0
    if window_length % 2 == 0:
        raise ValueError(f"The window length must be an odd number, for example {window_length + 1}.")
    # with too few points the curve goes through every point, and nothing is smoothed
    if window_length <= poly_order:
        raise ValueError("The window length must be greater than the polynomial order.")
    # the window can't be longer than the whole recording
    if window_length > len(y):
        raise ValueError(f"The window length can't be greater than the number of points ({len(y)}).")
    return savgol_filter(y, window_length, poly_order)


def calibrate(y, factor):
    """Deflection [nm] -> force [nN]: the signal multiplied by the calibration factor (Hooke's law, F = k * x)."""
    return y * factor
