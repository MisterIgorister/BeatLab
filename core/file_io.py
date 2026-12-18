"""Reading recordings from text files. No Qt: can be used and tested without any window."""


def split_line(line):
    """Cut one line of a file into its columns."""
    if ";" in line:
        return line.split(";")
    words = line.split()  # cut at spaces and tabs
    # still one word ("0.5,1.2") or a comma after the first word ("0.5, 1.2"): the commas separate the columns
    if len(words) == 1 or (len(words) > 1 and words[0].endswith(",")):
        return line.split(",")
    return words


def to_number(word):
    """Turn a word into a number; a decimal comma is fine too: "0,25" -> 0.25."""
    return float(word.replace(",", "."))


def read_recording(file_path):
    """Read a text file with time [s] and signal in its first two columns.

    Returns three lists: times, signal values and the lines that start with "#".
    Raises ValueError with a message for the user when the file cannot be used.
    """
    try:
        # errors="replace": a strange letter in the header (for example µ) doesn't stop the reading
        with open(file_path, "r", encoding="utf-8-sig", errors="replace") as file:
            lines = file.read().splitlines()  # a list with all lines of the file
    except OSError as error:
        raise ValueError(f"The file could not be read: {error}")

    x_values = []
    y_values = []
    info_lines = []
    for line_number, line in enumerate(lines, start=1):
        if line.startswith("#"):
            info_lines.append(line)  # not data: our notes from an exported file
            continue  # go to the next line
        columns = split_line(line)
        if len(columns) < 2:  # an empty line, or a time without its signal
            continue
        try:
            x = to_number(columns[0])
            y = to_number(columns[1])
        except ValueError:
            if len(x_values) == 0:  # no numbers yet, so this is still the header: skip it
                continue
            raise ValueError(f"Line {line_number} of the file can't be read: {line[:50]}")
        x_values.append(x)
        y_values.append(y)

    if len(x_values) < 3:
        raise ValueError("No data found. The file needs two columns with numbers: time and signal.")
    return x_values, y_values, info_lines
