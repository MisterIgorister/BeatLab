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


def info_lines(file_name, mode, next_step, steps, beats, glitches):
    """The lines for the top of an exported file; every line starts with "#".

    beats  the applied Beats, or None when no beats were applied yet.
    glitches  indices of the peaks that the user marked as glitches.
    """
    lines = ["# CardioMyoLyser",
             f"# file: {file_name}",
             f"# mode: {mode}",
             f"# next step: {next_step}"]
    for step in steps:
        lines.append("# step: " + step_text(step))
    if beats is not None:  # only when the beats were applied
        # str() turns each number into text, join puts a space between them
        lines.append("# onsets: " + " ".join(str(index) for index in beats.onsets))
        lines.append("# peaks: " + " ".join(str(index) for index in beats.peaks))
        lines.append("# ends: " + " ".join(str(index) for index in beats.ends))
        lines.append("# levels: " + " ".join(str(level) for level in beats.levels))
        # int() turns True into 1 and False into 0
        lines.append("# gaps: " + " ".join(str(int(gap)) for gap in beats.follows_gap))
        lines.append("# cut off: " + " ".join(str(int(cut)) for cut in beats.cut_off))
        lines.append("# cut start: " + " ".join(str(int(cut)) for cut in beats.cut_start))
        lines.append("# glitches: " + " ".join(str(index) for index in glitches))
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
    """The opposite of info_lines: a dictionary with everything from the lines that start with "#".

    Files saved before the beats had onsets and ends have "# minima:" and "# maxima:" lines instead;
    their beats are made from these: onset = minimum before the peak, end = minimum after it.
    """
    # these values stay when the file is an ordinary recording
    info = {"file": "", "mode": "", "next step": "normalise", "steps": [],
            "onsets": [], "peaks": [], "ends": [], "levels": [], "gaps": [], "cut off": [],
            "glitches": [], "cut start": []}
    if len(lines) == 0 or lines[0] != "# CardioMyoLyser":
        return info

    minima, maxima = [], []  # only for files saved by an older version
    try:
        for line in lines[1:]:  # without the first line
            key, _, value = line[2:].partition(": ")  # line[2:] = the line without "# "
            if key == "step":
                info["steps"].append(read_step(value))
            elif key in ("onsets", "peaks", "ends", "gaps", "cut off", "cut start", "glitches"):
                info[key] = [int(word) for word in value.split()]
            elif key == "levels":
                info["levels"] = [float(word) for word in value.split()]  # heights, so decimal numbers
            elif key == "minima":
                minima = [int(word) for word in value.split()]
            elif key == "maxima":
                maxima = [int(word) for word in value.split()]
            else:
                info[key] = value
    except ValueError:
        raise ValueError("The lines with # at the top of the file are damaged.")

    if len(info["peaks"]) == 0 and len(maxima) > 0:  # an older file: make the beats from the extrema
        info["onsets"] = minima[:-1]  # all minima except the last one
        info["peaks"] = maxima
        info["ends"] = minima[1:]  # all minima except the first one

    # somebody could change the file by hand, so check the values before we use them
    if info["next step"] not in ("normalise", "baseline", "extrema", "calibrate", "analyse"):
        raise ValueError(f"Unknown next step in the file: {info['next step']}")
    if info["next step"] in ("calibrate", "analyse") and len(info["peaks"]) == 0:
        raise ValueError("The beats are missing in the file.")
    if not len(info["onsets"]) == len(info["peaks"]) == len(info["ends"]):
        raise ValueError("The onsets, peaks and ends in the file don't fit together.")
    # files saved before the levels existed have none (length 0); that is fine too
    if len(info["levels"]) not in (0, len(info["peaks"])):
        raise ValueError("The levels in the file don't fit its beats.")
    if len(info["gaps"]) not in (0, len(info["peaks"])):  # 0: an older file without gaps
        raise ValueError("The gaps in the file don't fit its beats.")
    if len(info["cut off"]) not in (0, len(info["peaks"])):  # 0: an older file without this line
        raise ValueError("The cut-off beats in the file don't fit its beats.")
    if len(info["cut start"]) not in (0, len(info["peaks"])):
        raise ValueError("The hidden starts in the file don't fit its beats.")
    positions = info["onsets"] + info["peaks"] + info["ends"] + info["glitches"]
    if max(positions, default=0) >= number_of_points:
        raise ValueError("The beats in the file don't fit its signal.")
    return info


def steps_rows(file_name, mode, steps):
    """The rows of the Excel sheet "Steps": the file, the mode and one row for every finished step."""
    rows = [["Property", "Value"],  # the titles
            ["File", file_name],
            ["Mode", mode]]
    for number, step in enumerate(steps, start=1):
        rows.append([f"Step {number}", step_text(step)])
    return rows
