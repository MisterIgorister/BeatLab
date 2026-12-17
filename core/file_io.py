"""Reading recordings from text files. No Qt: can be used and tested without any window."""


def read_recording(file_path):
    """Read time [s] and signal from an AFM text file; returns two lists (x_values, y_values).

    File format: the first two words are a header ("s nm"), after that time and signal alternate.
    Raises ValueError with a message for the user when the file cannot be used.
    """
    try:
        with open(file_path, "r") as file:
            raw_data = file.read().split()       # all words of the file, in order
    # FIX 2: other reading problems (no permission, a file in another text encoding) crashed the program;
    # only FileNotFoundError was caught.
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"The file could not be read: {error}")

    x_values = []
    y_values = []
    # word 0 and 1 are the header; from word 2 on: even position = time, odd position = signal
    for i in range(2, len(raw_data)):
        try:
            number = float(raw_data[i])
        except ValueError:
            raise ValueError(f"Invalid value in the file: {raw_data[i]!r}")
        if i % 2 == 0:
            x_values.append(number)
        else:
            y_values.append(number)

    # FIX 3: a file with an odd number of values (a time without its signal) or no values at all
    # produced x and y of different lengths and crashed later in plot_data / normalise_to_zero.
    if len(y_values) < len(x_values):
        x_values = x_values[:len(y_values)]
    if len(x_values) < 3:
        raise ValueError("The file contains no data (or almost none).")
    return x_values, y_values
