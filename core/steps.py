"""The list of finished processing steps as text. No Qt: can be used and tested without any window.

One step is a pair: its name and a dictionary with its values, for example
("Remove background", {"polynomial order": 2}).
"""


def step_text(step):
    """One step as a line of text: "Remove background: polynomial order = 2"."""
    name, values = step  # take the pair apart
    if not values:       # an empty dictionary: this step has no values
        return name
    parts = [f"{key} = {value}" for key, value in values.items()]
    return name + ": " + ", ".join(parts)  # join puts a comma between the parts


def info_lines(file_name, mode, next_step, steps, minima, maxima):
    """The lines for the top of an exported file; every line starts with "#"."""
    lines = ["# CardioMyoLyser",
             f"# file: {file_name}",
             f"# mode: {mode}",
             f"# next step: {next_step}"]
    for step in steps:
        lines.append("# step: " + step_text(step))
    if len(maxima) > 0:  # only when the extrema were found
        # str() turns each number into text, join puts a space between them
        lines.append("# minima: " + " ".join(str(index) for index in minima))
        lines.append("# maxima: " + " ".join(str(index) for index in maxima))
    return lines


def read_step(text):
    """The opposite of step_text: make the pair (name, values) from a line of text."""
    # partition cuts the text at the first ": " into three pieces: before, ": ", after
    name, _, values_text = text.partition(": ")
    values = {}
    if values_text:
        for part in values_text.split(", "):
            key, number = part.split(" = ")
            # isdigit: only digits, so it is a whole number (2 and not 2.0)
            values[key] = int(number) if number.isdigit() else float(number)
    return name, values


def read_info(lines, number_of_points):
    """The opposite of info_lines: a dictionary with everything from the lines that start with "#"."""
    # these values stay when the file is an ordinary recording
    info = {"file": "", "mode": "", "next step": "normalise", "steps": [], "minima": [], "maxima": []}
    if len(lines) == 0 or lines[0] != "# CardioMyoLyser":
        return info

    try:
        for line in lines[1:]:  # without the first line
            key, _, value = line[2:].partition(": ")  # line[2:] = the line without "# "
            if key == "step":
                info["steps"].append(read_step(value))
            elif key == "minima" or key == "maxima":
                info[key] = [int(word) for word in value.split()]
            else:
                info[key] = value
    except ValueError:
        raise ValueError("The lines with # at the top of the file are damaged.")

    # somebody could change the file by hand, so check the values before we use them
    if info["next step"] not in ("normalise", "baseline", "extrema", "calibrate", "analyse"):
        raise ValueError(f"Unknown next step in the file: {info['next step']}")
    if info["next step"] in ("calibrate", "analyse") and len(info["maxima"]) == 0:
        raise ValueError("The minima and maxima are missing in the file.")
    if max(info["minima"] + info["maxima"], default=0) >= number_of_points:
        raise ValueError("The minima and maxima in the file don't fit its signal.")
    return info

def steps_rows(file_name, mode, steps):
    """The rows of the Excel sheet "Steps": the file, the mode and one row for every finished step."""
    rows = [["Property", "Value"],  # the titles
            ["File", file_name],
            ["Mode", mode]]
    for number, step in enumerate(steps, start=1):
        rows.append([f"Step {number}", step_text(step)])
    return rows
