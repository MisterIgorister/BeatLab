"""Writing results to .txt and .csv files. No Qt: can be used and tested without any window."""
import csv


def write_xy(file_path, x, y, file_format, info_lines=()):
    """Two columns, time and signal, as "txt" (separated by spaces) or "csv"; info_lines go above them."""
    with open(file=file_path, mode="w", newline="", encoding="utf-8") as file:
        for line in info_lines:  # without info_lines this loop does nothing
            file.write(line + "\n")
        if file_format == "txt":
            file.write("x   y\n")
            for xi, yi in zip(x, y):
                file.write(f"{xi}    {yi}\n")
        else:
            writer = csv.writer(file)
            writer.writerow(["x", "y"])
            for xi, yi in zip(x, y):
                writer.writerow([xi, yi])


def write_table(file_path, headers, row_labels, rows, file_format):
    """A results table: `headers` on top, one row per entry of `rows`, its label from `row_labels` in front.

    txt: columns 20 characters wide, numbers with 5 decimals; csv: numbers rounded to 5 decimals.
    """
    with open(file=file_path, mode="w", newline="") as file:
        if file_format == "txt":
            for header in headers:
                file.write(f"{header:^20}")
            file.write("\n")
            for label, line in zip(row_labels, rows):
                file.write(f"{label:^20}")
                for entry in line:
                    if isinstance(entry, str):  # a word, for example "yes"
                        file.write(f"{entry:^20}")
                    else:
                        file.write(f"{entry:^20.5f}")
                file.write("\n")  # the row is finished: go to the next line
        else:
            writer = csv.writer(file)
            writer.writerow(headers)
            for label, line in zip(row_labels, rows):
                # a word stays as it is, a number is rounded
                writer.writerow([label] + [entry if isinstance(entry, str) else round(entry, 5) for entry in line])
