"""AnalysisWindow: metrics of every beat, a statistics summary and a viewer for single beats.

The window only shows results; they are calculated in core/metrics.py and written to files by export/tables.py
and export/excel.py.
"""
import os

from PyQt5.QtCore import QSize, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget,
                             QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core import metrics
from export import excel, tables
from gui.dialogs import ask_excel_path, show_error
from gui.plot_canvas import PlotCanvas


class AnalysisWindow(QWidget):
    """Results of one recording: metrics of every beat, a statistics summary and a viewer for single beats.

    Beat i goes from beats.onsets[i] to beats.ends[i], with its highest point at beats.peaks[i].
    """

    analysis_closed = pyqtSignal()      # sent to the main window when this window is closed

    def __init__(self, x_data, y_data, beats, unit="nN",
                 file_name="", steps_rows=()):
        """Keep the data, calculate all results, create the widgets, then build the layout in init_ui().

        unit  "nN" (calibrated, Force mode) or "nm" (Deflection mode), used in the column titles.
        file_name, steps_rows  the name of the recording and its finished steps, for the Excel file.
        """
        super().__init__()
        self.setWindowTitle("Data Analysis")
        self.unit = unit
        self.file_name = file_name  # the name of the recording
        self.steps_rows = steps_rows  # the finished steps, for the Excel file

        self.freq_label = QLabel("", self)
        self.tabs = QTabWidget(self)  # the pages with the tabs at the top
        # ---- tab "Per beat"
        self.beats_table = QTableWidget(self)
        self.export_beats_txt = QPushButton("Export table as txt", self)
        self.export_beats_csv = QPushButton("Export table as csv", self)
        # ---- tab "Statistics"
        self.stats_table = QTableWidget(self)
        self.export_stats_txt = QPushButton("Export table as txt", self)
        self.export_stats_csv = QPushButton("Export table as csv", self)
        # ---- under the tabs
        self.export_excel_button = QPushButton("Export all results as Excel", self)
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

        # all results are calculated once, here: one row per beat, and one row per statistic
        self.per_contraction_data = metrics.per_beat_metrics(self.x_data, self.y_data, self.beats)
        self.stats_data = metrics.summary_statistics(self.per_contraction_data, self.y_data)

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
        """Put the frequency, the tabs and the Excel button under each other, then connect the buttons."""
        self.setStyleSheet("font-family: Arial; font-size: 16px;")
        freq = metrics.frequency(self.x_data, self.beats)
        self.freq_label.setText(f"Frequency: f = {freq:.2f} [Hz]")

        # addTab(page, title): every page is made by its own method
        self.tabs.addTab(self.build_beats_tab(), "Per beat")
        self.tabs.addTab(self.build_stats_tab(), "Statistics")
        self.tabs.addTab(self.build_single_beat_tab(), "Single beat")

        layout = QVBoxLayout()
        layout.addWidget(self.freq_label)
        layout.addWidget(self.tabs, 1)  # 1 = the tabs take all the remaining height
        layout.addWidget(self.export_excel_button)
        self.setLayout(layout)

        # lambda: the method needs a value ("txt" or "csv"), so we can't pass only its name
        self.export_beats_txt.clicked.connect(lambda: self.export_beats_table("txt"))
        self.export_beats_csv.clicked.connect(lambda: self.export_beats_table("csv"))
        self.export_stats_txt.clicked.connect(lambda: self.export_stats_table("txt"))
        self.export_stats_csv.clicked.connect(lambda: self.export_stats_table("csv"))
        self.export_excel_button.clicked.connect(self.export_excel)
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

    def build_beats_tab(self):
        """The page "Per beat": one table row per beat, and its two export buttons."""
        page = QWidget()  # an empty page
        layout = QVBoxLayout(page)
        layout.addWidget(self.beats_table)
        layout.addLayout(self.make_row([self.export_beats_txt, self.export_beats_csv]))

        beat_numbers = [str(i + 1) for i in range(self.number_of_beats)]
        self.show_table(self.beats_table, self.metric_headers(), beat_numbers, self.per_contraction_data)
        return page

    def build_stats_tab(self):
        """The page "Statistics": min, max, mean, SD and median of every metric, and its two export buttons."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.stats_table)
        layout.addLayout(self.make_row([self.export_stats_txt, self.export_stats_csv]))

        headers = self.metric_headers() + [self.signal_header()]
        self.show_table(self.stats_table, headers, metrics.STATISTICS, self.stats_data)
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
        """Put numbers (rounded to 5 decimals) into the given table widget."""
        table.setRowCount(len(rows))
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setVerticalHeaderLabels(row_labels)
        for i, line in enumerate(rows):
            for j, value in enumerate(line):
                table.setItem(i, j, QTableWidgetItem(str(round(value, 5))))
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
        """Save the table "Per beat" as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, "_results_table_beats")
        if not file_path:  # the user pressed Cancel
            return
        beat_numbers = [i + 1 for i in range(self.number_of_beats)]  # beats are numbered from 1
        tables.write_table(file_path, ["Beat #"] + self.metric_headers(), beat_numbers,
                           self.per_contraction_data, file_format)

    def export_stats_table(self, file_format):
        """Save the table "Statistics" as "txt" or "csv"."""
        file_path = self.ask_save_path(file_format, "_results_table_statistics")
        if not file_path:  # the user pressed Cancel
            return
        tables.write_table(file_path, [""] + self.metric_headers() + [self.signal_header()],
                           metrics.STATISTICS, self.stats_data, file_format)

    def export_excel(self):
        """Save both tables and the finished steps as one Excel file with three sheets."""
        file_path = ask_excel_path(self, self.file_name, "_results_table")
        if not file_path:  # the user pressed Cancel
            return

        # sheet 1: one row per beat, its number in front
        beat_rows = [["Beat #"] + self.metric_headers()]
        for number, line in enumerate(self.per_contraction_data, start=1):
            beat_rows.append([number] + list(line))  # list(): turns a NumPy row into an ordinary list

        # sheet 2: Min, Max, Mean, SD, Median, and the frequency under them
        stats_rows = [["Statistic"] + self.metric_headers() + [self.signal_header()]]
        for name, line in zip(metrics.STATISTICS, self.stats_data):
            stats_rows.append([name] + list(line))
        stats_rows.append([])  # an empty row
        stats_rows.append(["Frequency [Hz]", metrics.frequency(self.x_data, self.beats)])

        try:
            excel.write_excel(file_path, [("Per contraction", beat_rows), ("Statistics", stats_rows),
                                          ("Steps", self.steps_rows)])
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
        self.canvas.axis.fill_between(peak_x, peak_y, level, color="#d3c5fc")  # fill down to the level, not to 0
        # axhline: a horizontal line across the whole plot
        self.canvas.axis.axhline(level, color="black", linestyle="--", label="Resting level")
        self.draw_relaxation(level)
        self.canvas.axis.legend()
        self.canvas.draw()

    def draw_relaxation(self, level):
        """Draw T50, T90 and FWHM of the current beat into the plot of this beat."""
        beat = self.curr_peak - 1  # beats are counted from 1, but arrays from 0
        row = self.per_contraction_data[beat]  # all metrics of this beat
        height, t50, t90, width = [row[metrics.METRICS.index(name)] for name in ("Amplitude", "T50", "T90", "FWHM")]
        # in this plot the beat starts at time 0, so the peak is at "rise time"
        peak_time = metrics.rise_time(self.x_data, self.beats)[beat]
        half = level + 0.5 * height  # half of the height, measured from the resting level

        # the FWHM line ends where the signal has fallen by 50 %, which is the T50 point
        self.canvas.axis.plot([peak_time + t50 - width, peak_time + t50], [half, half], color="blue", label="FWHM")
        self.canvas.axis.plot(peak_time + t50, half, "o", color="green", label="T50")
        self.canvas.axis.plot(peak_time + t90, level + 0.1 * height, "s", color="orange", label="T90")
