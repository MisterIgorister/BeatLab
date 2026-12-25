"""Reading recordings from text and Excel files. No Qt: can be used and tested without any window."""
import math
from zipfile import BadZipFile

from openpyxl import load_workbook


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
    number = float(word.replace(",", "."))
    if not math.isfinite(number):  # "nan" and "inf" are numbers for Python, but we can't calculate with them
        raise ValueError(f"Not a number: {word}")
    return number


def read_recording(file_path):
    """Read a text file with time [s] and signal in its first two columns.

    Returns three lists: times, signal values and the lines that start with "#".
    Raises ValueError with a message for the user when the file cannot be used.
    """
    if file_path.lower().endswith(".xlsx"):  # an Excel file has its own reader
        return read_excel(file_path)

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


def read_excel(file_path):
    """Read an Excel file with time [s] and signal in its first two columns.

    Returns the same three lists as read_recording and raises the same kind of errors.
    """
    try:
        # data_only=True: for a cell with a formula we get its result, not the formula
        workbook = load_workbook(file_path, data_only=True)
    except (OSError, BadZipFile, KeyError) as error:  # BadZipFile, KeyError: it isn't a real Excel file
        raise ValueError(f"The Excel file could not be read: {error}")

    if "Per contraction" in workbook.sheetnames:  # saved from the analysis window
        raise ValueError("This file has the results of an analysis, not a signal. "
                         "Open the file saved with \"Export data as Excel\".")

    x_values = []
    y_values = []
    sheet = workbook.worksheets[0]  # the first sheet
    # values_only=True: we get the numbers themselves, not the cells with their colours and fonts
    for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
        if len(row) < 2 or row[0] is None or row[1] is None:  # None = an empty cell
            continue
        try:
            x = to_number(str(row[0]))  # str(): a cell can hold a number or a text like "0,25"
            y = to_number(str(row[1]))
        except ValueError:
            if len(x_values) == 0:  # no numbers yet, so this is still the header: skip it
                continue
            raise ValueError(f"Row {row_number} of the Excel file can't be read.")
        x_values.append(x)
        y_values.append(y)

    if len(x_values) < 3:
        raise ValueError("No data found. The first sheet needs two columns with numbers: time and signal.")

    # our own files have a sheet with the same "#" lines as the txt and csv files
    info_lines = []
    if "Program data" in workbook.sheetnames:
        for row in workbook["Program data"].iter_rows(values_only=True):
            info_lines.append(str(row[0]))
    return x_values, y_values, info_lines
