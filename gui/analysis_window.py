"""AnalysisWindow: metrics of every beat, a statistics summary and a viewer for single beats.

The window only shows results; they are calculated in core/metrics.py and written to files by export/tables.py
and export/excel.py.
"""
import os

import numpy as np
from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core import metrics
from export import excel, tables
from gui.dialogs import ask_excel_path, show_error
from gui.plot_canvas import PlotCanvas

INTERVAL_HEADERS = ["Interval [s]", "Rate [beats/min]"]  # column titles of the table "Intervals"


class AnalysisWindow(QWidget):
    """Results of one recording: metrics of every beat, a statistics summary and a viewer for single beats.

    Beat i goes from beats.onsets[i] to beats.ends[i], with its highest point at beats.peaks[i].
    """

    analysis_closed = pyqtSignal()      # sent to the main window when this window is closed

    def __init__(self, x_data, y_data, beats, unit="nN",
                 file_name="", steps_rows=(), glitch_times=()):
        """Keep the data, calculate all results, create the widgets, then build the layout in init_ui().

        unit  "nN" (calibrated, Force mode) or "nm" (Deflection mode), used in the column titles.
        glitch_times  the times [s] of the peaks that the user marked as glitches.
        file_name, steps_rows  the name of the recording and its finished steps, for the Excel file.
        """
        super().__init__()
        self.setWindowTitle("Data Analysis")
        self.unit = unit
        self.file_name = file_name  # the name of the recording
        self.steps_rows = steps_rows  # the finished steps, for the Excel file

        self.glitch_times = glitch_times
        self.freq_label = QLabel("", self)
        self.freq_label.setWordWrap(True)  # a long text goes on in the next line
        self.tabs = QTabWidget(self)  # the pages with the tabs at the top
        # ---- tab "Per beat"
        self.beats_table = QTableWidget(self)
        self.export_beats_txt = QPushButton("Export table as txt", self)
        self.export_beats_csv = QPushButton("Export table as csv", self)
        self.export_beats_xlsx = QPushButton("Export table as Excel", self)
        # ---- tab "Statistics"
        self.stats_table = QTableWidget(self)
        self.outlier_label = QLabel("", self)
        self.outlier_label.setWordWrap(True)  # a long text goes on in the next line
        self.export_stats_txt = QPushButton("Export table as txt", self)
        self.export_stats_csv = QPushButton("Export table as csv", self)
        self.export_stats_xlsx = QPushButton("Export table as Excel", self)
        # ---- tab "Intervals"
        self.interval_label = QLabel("", self)
        self.intervals_table = QTableWidget(self)
        self.export_intervals_txt = QPushButton("Export table as txt", self)
        self.export_intervals_csv = QPushButton("Export table as csv", self)
        self.export_intervals_xlsx = QPushButton("Export table as Excel", self)
        # ---- tab "Single beat"
        self.prev_button = QPushButton("Prev", self)
        self.next_button = QPushButton("Next", self)
        self.curr_peak = 1                  # number of the beat shown in the plot (counted from 1)
        self.canvas = PlotCanvas(parent=self)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.export_peak_txt = QPushButton("Export data as txt", self)
        self.export_peak_csv = QPushButton("Export data as csv", self)
        self.export_peak_excel = QPushButton("Export data as Excel", self)

        self.x_data = x_data.copy()
        self.y_data = y_data.copy()
        self.beats = beats.copy()  # our own copy: changes in the main window don't reach this window
        self.number_of_beats = len(self.beats)

        # one True / False per beat: does it count in the statistics? At the start, all beats do
        self.included = np.ones(self.number_of_beats, dtype=bool)

        # one row per beat; the statistics are calculated in update_statistics()
        self.per_contraction_data = metrics.per_beat_metrics(self.x_data, self.y_data, self.beats)
        # a table of the same size: True where a number is very different from the other beats
        self.outliers = metrics.find_outliers(self.x_data, self.per_contraction_data)

        self.resize(QSize(1000, 700))

        self.init_ui()

    def metric_headers(self):
        """Column titles of all metrics, in the unit of the signal."""
        u = self.unit
        units = {"Amplitude": u, "Rise Time": "s", "Fall Time": "s", "Duration": "s", "AUC": f"{u}*s",
                 "Rise Slope": f"{u}/s", "Fall Slope": f"{u}/s",
                 "T50": "s", "T90": "s", "FWHM": "s"}
        return [f"{name} [{units[name]}]" for name in metrics.METRICS]

    def signal_header(self):
        """Title of the last statistics column.

        This column summarises EVERY sample of the signal (including the resting parts between beats),
        not the force of the contractions - that is the Amplitude column.
        """
        return f"Whole signal [{self.unit}]"

    def init_ui(self):
        """Put the frequency and the tabs under each other, then connect the buttons."""
        self.setStyleSheet("font-family: Arial; font-size: 16px;")

        # addTab(page, title): every page is made by its own method
        self.tabs.addTab(self.build_beats_tab(), "Per beat")
        self.tabs.addTab(self.build_stats_tab(), "Statistics")
        self.tabs.addTab(self.build_intervals_tab(), "Intervals")
        self.tabs.addTab(self.build_single_beat_tab(), "Single beat")

        layout = QVBoxLayout()
        layout.addWidget(self.freq_label)
        layout.addWidget(self.tabs, 1)  # 1 = the tabs take all the remaining height
        self.setLayout(layout)

        # lambda: the method needs a value ("txt" or "csv"), so we can't pass only its name
        self.export_beats_txt.clicked.connect(lambda: self.export_beats_table("txt"))
        self.export_beats_csv.clicked.connect(lambda: self.export_beats_table("csv"))
        self.export_stats_txt.clicked.connect(lambda: self.export_stats_table("txt"))
        self.export_stats_csv.clicked.connect(lambda: self.export_stats_table("csv"))
        self.export_beats_xlsx.clicked.connect(self.export_beats_excel)
        self.export_stats_xlsx.clicked.connect(self.export_stats_excel)
        self.export_intervals_txt.clicked.connect(lambda: self.export_intervals_table("txt"))
        self.export_intervals_csv.clicked.connect(lambda: self.export_intervals_table("csv"))
        self.export_intervals_xlsx.clicked.connect(self.export_intervals_excel)
        self.next_button.clicked.connect(self.next_clicked)
        self.prev_button.clicked.connect(self.prev_clicked)
        self.export_peak_txt.clicked.connect(lambda: self.export_beat("txt"))
        self.export_peak_csv.clicked.connect(lambda: self.export_beat("csv"))
        self.export_peak_excel.clicked.connect(self.export_beat_excel)

    def make_row(self, buttons):
        """Return a row with the given buttons next to each other."""
        row = QHBoxLayout()
        for button in buttons:
            row.addWidget(button)
        return row

    def build_intervals_tab(self):
        """The page "Intervals": the time between neighbouring beats, how regular it is, and three export buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.interval_label)
        layout.addWidget(self.intervals_table)
        layout.addLayout(self.make_row([self.export_intervals_txt, self.export_intervals_csv,
                                        self.export_intervals_xlsx]))

        self.update_intervals()
        return page

    def update_intervals(self):
        """Calculate the intervals between the included beats and show them."""
        first_beats, values = metrics.beat_intervals(self.x_data, self.beats, self.included)
        # index 0 is beat 1, so the first interval is "1 to 2"
        self.interval_names = [f"{i + 1} to {i + 2}" for i in first_beats]
        # two numbers per interval: its length, and how many beats per minute that would be
        self.interval_rows = [[value, 60 / value] for value in values]
        self.show_table(self.intervals_table, INTERVAL_HEADERS, self.interval_names, self.interval_rows)

        self.interval_stats = metrics.interval_statistics(first_beats, values)
        mean, sd, cv, rmssd = self.interval_stats
        text = f"Mean: {mean:.3f} s     SD: {sd:.3f} s     CV: {cv:.1f} %     RMSSD: {rmssd:.3f} s"
        gaps = [f"{i} to {i + 1}" for i in np.flatnonzero(self.beats.follows_gap)]
        if gaps:  # an empty list counts as False
            # \n = a new line
            text += "\nNot used, because a left-out peak is in between: " + ", ".join(gaps)
        self.interval_label.setText(text)

    def build_beats_tab(self):
        """The page "Per beat": one table row per beat, and its three export buttons."""
        page = QWidget()  # an empty page
        layout = QVBoxLayout(page)
        layout.addWidget(self.beats_table)
        layout.addWidget(self.outlier_label)
        # flatnonzero: the positions of all True values; + 1 because beats are counted from 1
        cut_beats = np.flatnonzero(self.beats.cut_off) + 1
        cut_starts = np.flatnonzero(self.beats.cut_start) + 1
        texts = []
        if len(cut_starts) > 0:
            texts.append("start hidden: beat " + ", ".join(str(number) for number in cut_starts))
        if len(cut_beats) > 0:
            texts.append("end hidden: beat " + ", ".join(str(number) for number in cut_beats))
        if texts:  # without hidden parts there is nothing to explain
            cut_label = QLabel("– = can't be measured, because the beat touches another peak     "
                               + "     ".join(texts))
            cut_label.setWordWrap(True)  # a long text goes on in the next line
            layout.addWidget(cut_label)
        layout.addLayout(self.make_row([self.export_beats_txt, self.export_beats_csv, self.export_beats_xlsx]))

        beat_numbers = [str(i + 1) for i in range(self.number_of_beats)]
        self.show_table(self.beats_table, self.metric_headers(), beat_numbers, self.per_contraction_data)
        self.mark_outliers()  # before add_tick_boxes, because that moves the columns
        self.add_tick_boxes()
        return page

    def mark_outliers(self):
        """Colour the possible outliers in the table "Per beat" yellow and list them under the table."""
        if self.number_of_beats < metrics.MIN_BEATS_FOR_OUTLIERS:
            self.outlier_label.setText(f"Possible outliers: not checked, because there are fewer than "
                                       f"{metrics.MIN_BEATS_FOR_OUTLIERS} beats")
            return

        texts = []  # one text per marked beat, for example "beat 3 (Amplitude, Duration)"
        for row in range(self.number_of_beats):
            names = []  # the marked metrics of this beat
            for column, name in enumerate(metrics.METRICS):
                if self.outliers[row, column]:
                    self.beats_table.item(row, column).setBackground(QColor("#ffeb96"))  # light yellow
                    names.append(name)
            if names:  # an empty list counts as False
                texts.append(f"beat {row + 1} ({', '.join(names)})")
        self.outlier_label.setText("Possible outliers: " + (", ".join(texts) if texts else "none"))

    def add_tick_boxes(self):
        """Put a new first column with one tick box per beat into the table "Per beat"."""
        self.beats_table.insertColumn(0)  # the other columns move one place to the right
        self.beats_table.setHorizontalHeaderItem(0, QTableWidgetItem("Include"))
        for row in range(self.number_of_beats):
            box = QTableWidgetItem()
            box.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)  # the user can tick it, but not type into it
            box.setCheckState(Qt.Checked)
            self.beats_table.setItem(row, 0, box)
        # connected only now: filling the table changes cells too, and that must not call beat_ticked
        self.beats_table.itemChanged.connect(self.beat_ticked)

    def beat_ticked(self, item):
        """The user ticked or unticked a beat: remember it, colour its row and renew the statistics."""
        if item.column() != 0:  # not a tick box: only the colour of a number was changed (see below)
            return
        row = item.row()
        self.included[row] = item.checkState() == Qt.Checked
        colour = QColor("black") if self.included[row] else QColor("darkgray")
        for column in range(1, self.beats_table.columnCount()):
            self.beats_table.item(row, column).setForeground(colour)
        self.update_statistics()
        self.update_intervals()

    def update_statistics(self):
        """Calculate the statistics and the frequency of the included beats and show them."""
        # [self.included] keeps only the rows with True
        self.stats_data = metrics.summary_statistics(self.per_contraction_data[self.included], self.y_data)
        headers = self.metric_headers() + [self.signal_header()]
        self.show_table(self.stats_table, headers, metrics.STATISTICS, self.stats_data)

        freq = metrics.frequency(self.x_data, self.beats, self.included)
        self.freq_label.setText(f"Frequency: f = {freq:.2f} [Hz]     Beats used: {self.beats_used()}\n"
                                f"Glitches left out by you: {self.times_text(self.glitch_times)}")

    def times_text(self, times):
        """How many peaks there are and when, for example "2 (at 14.5 s, 31.0 s)"."""
        if len(times) == 0:
            return "0"
        return f"{len(times)} (at " + ", ".join(f"{time:.1f} s" for time in times) + ")"

    def showEvent(self, event):
        """Qt calls this when the window appears: only now the size of the letters is known."""
        super().showEvent(event)  # first do what Qt normally does
        for table in (self.beats_table, self.stats_table, self.intervals_table):
            table.resizeColumnsToContents()  # wide enough, so no number is cut to "0..."

    def beats_used(self):
        """How many beats count in the statistics, for example "5 of 6"."""
        return f"{np.sum(self.included)} of {self.number_of_beats}"  # sum: True counts as 1, False as 0

    def build_stats_tab(self):
        """The page "Statistics": min, max, mean, SD and median of every metric, and three export buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.stats_table)
        layout.addLayout(self.make_row([self.export_stats_txt, self.export_stats_csv, self.export_stats_xlsx]))

        self.update_statistics()
        return page

    def build_single_beat_tab(self):
        """The page "Single beat": the plot of one beat, Prev / Next and three export buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)  # 1 = the plot takes all the remaining height
        layout.addLayout(self.make_row([self.prev_button, self.next_button]))
        layout.addLayout(self.make_row([self.export_peak_txt, self.export_peak_csv, self.export_peak_excel]))

        self.draw_peak()
        self.prev_next_controller()
        return page

    def show_table(self, table, headers, row_labels, rows):
        """Put numbers (rounded to 5 decimals) into the given table widget; the user can't change them."""
        # NoEditTriggers: no click or key opens a cell for typing
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setRowCount(len(rows))
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setVerticalHeaderLabels(row_labels)
        for i, line in enumerate(rows):
            for j, value in enumerate(line):
                # isnan: True when there is no number
                text = "–" if np.isnan(value) else str(round(value, 5))
                table.setItem(i, j, QTableWidgetItem(text))
        table.resizeColumnsToContents()  # wide enough for the titles and the numbers

    def ask_save_path(self, file_format, ending):
        """Ask where to save a "txt" or "csv" file; returns the path, or "" if the user pressed Cancel.

        ending  what comes after the name of the recording in the suggested name, for example "_beat_2".
        """
        # splitext cuts off the old extension: "Ms.407.txt" -> "Ms.407"; then we add our own ending
        suggested_name = os.path.splitext(self.file_name)[0] + ending + "." + file_format
        file_filter = "Text Files (*.txt)" if file_format == "txt" else "CSV Files (*.csv)"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", suggested_name, file_filter)
        return file_path

    def export_beats_table(self, file_format):
        """Save the included beats of the table "Per beat" as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, "_results_table_beats")
        if not file_path:  # the user pressed Cancel
            return
        # only the included beats; they keep their numbers from the window, for example 1, 2, 4
        beat_numbers = np.flatnonzero(self.included) + 1  # flatnonzero: the positions of all True values
        tables.write_table(file_path, ["Beat #"] + self.metric_headers(), beat_numbers,
                           self.per_contraction_data[self.included], file_format)

    def export_stats_table(self, file_format):
        """Save the table "Statistics" as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, "_results_table_statistics")
        if not file_path:  # the user pressed Cancel
            return
        tables.write_table(file_path, [""] + self.metric_headers() + [self.signal_header()],
                           metrics.STATISTICS, self.stats_data, file_format)

    def export_beats_excel(self):
        """Save the included beats as an Excel file; the second sheet shows the finished steps."""
        file_path = ask_excel_path(self, self.file_name, "_results_table_beats")
        if not file_path:  # the user pressed Cancel
            return

        # one row per included beat, its number in front; excluded beats are left out
        rows = [["Beat #"] + self.metric_headers()]  # the first row: the titles
        for number, line in enumerate(self.per_contraction_data, start=1):
            if self.included[number - 1]:  # beats are counted from 1, but arrays from 0
                rows.append([number] + list(line))  # list(): turns a NumPy row into an ordinary list

        try:
            excel.write_excel(file_path, [("Per contraction", rows), ("Steps", self.steps_rows)])
        except OSError as error:  # for example: the file is open in Excel, or the folder is read-only
            show_error(f"The file could not be saved: {error}", self)

    def export_stats_excel(self):
        """Save the table "Statistics" and the frequency as an Excel file; the second sheet shows the steps."""
        file_path = ask_excel_path(self, self.file_name, "_results_table_statistics")
        if not file_path:  # the user pressed Cancel
            return

        # one row per statistic (min, max, mean, SD, median), and the frequency under them
        rows = [["Statistic"] + self.metric_headers() + [self.signal_header()]]
        for name, line in zip(metrics.STATISTICS, self.stats_data):
            rows.append([name] + list(line))
        rows.append([])  # an empty row
        rows.append(["Frequency [Hz]", metrics.frequency(self.x_data, self.beats, self.included)])
        rows.append(["Beats used", self.beats_used()])
        rows.append(["Glitches", self.times_text(self.glitch_times)])

        try:
            excel.write_excel(file_path, [("Statistics", rows), ("Steps", self.steps_rows)])
        except OSError as error:
            show_error(f"The file could not be saved: {error}", self)

    def export_intervals_table(self, file_format):
        """Save the table "Intervals" as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, "_results_table_intervals")
        if not file_path:  # the user pressed Cancel
            return
        tables.write_table(file_path, ["Beats"] + INTERVAL_HEADERS, self.interval_names,
                           self.interval_rows, file_format)

    def export_intervals_excel(self):
        """Save the table "Intervals" and its statistics as an Excel file; the second sheet shows the steps."""
        file_path = ask_excel_path(self, self.file_name, "_results_table_intervals")
        if not file_path:  # the user pressed Cancel
            return

        rows = [["Beats"] + INTERVAL_HEADERS]  # the first row: the titles
        for name, line in zip(self.interval_names, self.interval_rows):
            rows.append([name] + line)
        rows.append([])  # an empty row
        for name, value in zip(metrics.INTERVAL_STATISTICS, self.interval_stats):
            rows.append([name, value])
        rows.append(["Beats used", self.beats_used()])
        rows.append(["Glitches", self.times_text(self.glitch_times)])

        try:
            excel.write_excel(file_path, [("Intervals", rows), ("Steps", self.steps_rows)])
        except OSError as error:
            show_error(f"The file could not be saved: {error}", self)

    def export_beat(self, file_format):
        """Save the beat shown in the plot (time, signal) as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, f"_beat_{self.curr_peak}")
        if not file_path:            # the user pressed Cancel
            return
        indices = metrics.beat_range(self.beats, self.curr_peak)
        tables.write_xy(file_path, self.x_data[indices], self.y_data[indices], file_format)

    def export_beat_excel(self):
        """Save the beat shown in the plot as an Excel file; the second sheet shows the finished steps."""
        file_path = ask_excel_path(self, self.file_name, f"_beat_{self.curr_peak}")
        if not file_path:  # the user pressed Cancel
            return

        signal_title = "Force [nN]" if self.unit == "nN" else "Deflection [nm]"
        beat_rows = [["Time [s]", signal_title]]  # the first row: the titles
        indices = metrics.beat_range(self.beats, self.curr_peak)
        for x, y in zip(self.x_data[indices], self.y_data[indices]):
            beat_rows.append([x, y])

        try:
            excel.write_excel(file_path, [(f"Beat {self.curr_peak}", beat_rows), ("Steps", self.steps_rows)])
        except OSError as error:  # for example: the file is open in Excel, or the folder is read-only
            show_error(f"The file could not be saved: {error}", self)

    def closeEvent(self, event):
        """Ask before closing; tell the main window when the window really closes."""
        if QMessageBox.question(self, "Confirm", "Do you want to close the window?",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.analysis_closed.emit()
            event.accept()
        else:
            event.ignore()

    def next_clicked(self):
        """Show the next beat."""
        self.curr_peak += 1
        self.prev_next_controller()
        self.draw_peak()

    def prev_clicked(self):
        """Show the previous beat."""
        self.curr_peak -= 1
        self.prev_next_controller()
        self.draw_peak()

    def prev_next_controller(self):
        """Enable "Prev" unless the first beat is shown, and "Next" unless the last beat is shown."""
        self.prev_button.setEnabled(self.curr_peak > 1)
        self.next_button.setEnabled(self.curr_peak < self.number_of_beats)

    def draw_peak(self):
        """Plot the current beat alone, its time starting at 0, with the area down to its resting level filled."""
        self.canvas.axis.clear()
        label = "Force" if self.unit == "nN" else "Deflection"
        self.canvas.draw_template(f"Peak #{self.curr_peak} Overview", x_label="Time [s]",
                                  y_label=f"{label} [{self.unit}]")
        indices = metrics.beat_range(self.beats, self.curr_peak)
        peak_x = self.x_data[indices] - self.x_data[indices][0]      # time from the start of this beat
        peak_y = self.y_data[indices]
        self.canvas.axis.plot(peak_x, peak_y, label="Contraction", color="#a80314")
        level = self.beats.levels[self.curr_peak - 1]  # beats are counted from 1, but arrays from 0
        # axhline: a horizontal line across the whole plot
        self.canvas.axis.axhline(level, color="black", linestyle="--", label="Resting level")
        beat = self.curr_peak - 1
        if not self.beats.cut_off[beat] and not self.beats.cut_start[beat]:  # otherwise the area is unknown
            self.canvas.axis.fill_between(peak_x, peak_y, level, color="#d3c5fc")  # fill down to the level, not to 0
        if not self.beats.cut_off[beat]:  # T50 and T90 need only the end of the beat
            self.draw_relaxation(level)
        self.canvas.axis.legend()
        self.canvas.draw()

    def draw_relaxation(self, level):
        """Draw T50, T90 and FWHM of the current beat into the plot of this beat."""
        beat = self.curr_peak - 1  # beats are counted from 1, but arrays from 0
        row = self.per_contraction_data[beat]  # all metrics of this beat
        height, t50, t90, width = [row[metrics.METRICS.index(name)] for name in ("Amplitude", "T50", "T90", "FWHM")]
        # in this plot the beat starts at time 0, so this is the time of the peak
        peak_time = self.x_data[self.beats.peaks[beat]] - self.x_data[self.beats.onsets[beat]]
        half = level + 0.5 * height  # half of the height, measured from the resting level

        # the FWHM line ends where the signal has fallen by 50 %, which is the T50 point
        if not np.isnan(width):
            self.canvas.axis.plot([peak_time + t50 - width, peak_time + t50], [half, half], color="blue",
                                  label="FWHM")
        self.canvas.axis.plot(peak_time + t50, half, "o", color="green", label="T50")
        self.canvas.axis.plot(peak_time + t90, level + 0.1 * height, "s", color="orange", label="T90")
