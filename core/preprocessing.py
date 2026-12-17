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
    if window_length <= poly_order:
        raise ValueError("Window length must be greater than polyorder!")
    # FIX 11: a window longer than the recording made savgol_filter raise ValueError and the program crash.
    try:
        return savgol_filter(y, window_length, poly_order)
    except ValueError as error:
        raise ValueError(f"The filter could not be applied: {error}")


def calibrate(y, factor):
    """Deflection [nm] -> force [nN]: the signal multiplied by the calibration factor (Hooke's law, F = k * x)."""
    return y * factor
