"""AnalysisWindow: metrics of every beat, a statistics summary and a viewer for single beats.

The window only shows results; they are calculated in core/metrics.py and written to files by export/tables.py
and export/excel.py.
"""
import os

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core import metrics
from export import excel, tables
from gui.dialogs import ask_excel_path, show_error
from gui.plot_canvas import PlotCanvas


class AnalysisWindow(QWidget):
    """Results of one recording: metrics of every beat, a statistics summary and a viewer for single beats.

    Beat i goes from minimum i to minimum i+1, with maximum i in between.
    """

    analysis_closed = pyqtSignal()      # sent to the main window when this window is closed

    def __init__(self, x_data, y_data, minima_indices, maxima_indices, unit="nN",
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
        self.contraction_button = QPushButton("Per Contraction", self)
        self.stats_button = QPushButton("Statistics Summary", self)
        self.stats_table = QTableWidget(self)
        self.export_txt_button = QPushButton("Export table as txt", self)
        self.export_css_button = QPushButton("Export table as csv", self)
        self.export_excel_button = QPushButton("Export all results as Excel", self)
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
        self.minima_indices = minima_indices.copy()
        self.maxima_indices = maxima_indices.copy()
        self.number_of_beats = metrics.number_of_beats(self.minima_indices)

        # all results are calculated once, here: one row per beat x 7 metrics, and 5 statistics x 8 columns
        self.per_contraction_data = metrics.per_beat_metrics(self.x_data, self.y_data, self.minima_indices,
                                                             self.maxima_indices)
        self.stats_data = metrics.summary_statistics(self.per_contraction_data, self.y_data)
        self.curr_table = None              # which table is shown: None, "contractions" or "stats"

        self.resize(QSize(750, 1000))

        self.init_ui()

    def metric_headers(self):
        """Column titles of the 7 metrics, in the unit of the signal."""
        u = self.unit
        units = {"Amplitude": u, "Rise Time": "s", "Fall Time": "s", "Duration": "s", "AUC": f"{u}*s",
                 "Rise Slope": f"{u}/s", "Fall Slope": f"{u}/s"}
        return [f"{name} [{units[name]}]" for name in metrics.METRICS]

    def signal_header(self):
        """Title of the 8th statistics column.

        This column summarises EVERY sample of the signal (including the resting parts between beats),
        not the force of the contractions - that is the Amplitude column.
        """
        return f"Whole signal [{self.unit}]"

    def init_ui(self):
        """Arrange the widgets, fill the table, draw the first beat and connect the buttons."""
        vbox = QVBoxLayout()
        hbox_top = QHBoxLayout()
        hbox_export = QHBoxLayout()
        hbox_prev_next = QHBoxLayout()
        hbox_export_graph = QHBoxLayout()

        hbox_top.addWidget(self.contraction_button)
        hbox_top.addWidget(self.stats_button)
        hbox_export.addWidget(self.export_txt_button)
        hbox_export.addWidget(self.export_css_button)
        hbox_export.addWidget(self.export_excel_button)
        hbox_prev_next.addWidget(self.prev_button)
        hbox_prev_next.addWidget(self.next_button)
        hbox_export_graph.addWidget(self.export_peak_txt)
        hbox_export_graph.addWidget(self.export_peak_csv)
        hbox_export_graph.addWidget(self.export_peak_excel)

        vbox.addWidget(self.freq_label)
        vbox.addLayout(hbox_top)
        vbox.addWidget(self.stats_table)
        vbox.addLayout(hbox_export)
        vbox.addWidget(self.toolbar)
        vbox.addWidget(self.canvas)
        vbox.addLayout(hbox_prev_next)
        vbox.addLayout(hbox_export_graph)

        self.setLayout(vbox)
        self.draw_peak()
        self.setStyleSheet("font-family: Arial; font-size: 16px;")
        self.stats_table.setMinimumSize(QSize(self.width() - 20, 250))

        freq = metrics.frequency(self.x_data, self.minima_indices)
        self.freq_label.setText(f"Frequency: f = {freq:.2f} [Hz]")
        self.freq_label.setAlignment(Qt.AlignLeft)
        self.fill_in_table()

        self.prev_next_controller()
        self.export_txt_button.clicked.connect(lambda: self.export_table("txt"))
        self.export_css_button.clicked.connect(lambda: self.export_table("csv"))
        self.export_excel_button.clicked.connect(self.export_excel)
        # both buttons toggle between the two tables; only the one for the hidden table is enabled
        self.stats_button.clicked.connect(self.fill_in_table)
        self.contraction_button.clicked.connect(self.fill_in_table)
        self.next_button.clicked.connect(self.next_clicked)
        self.prev_button.clicked.connect(self.prev_clicked)
        self.export_peak_txt.clicked.connect(lambda: self.export_beat("txt"))
        self.export_peak_csv.clicked.connect(lambda: self.export_beat("csv"))
        self.export_peak_excel.clicked.connect(self.export_beat_excel)

    def show_table(self, headers, row_labels, rows):
        """Put a table of numbers (rounded to 5 decimals) into the table widget."""
        self.stats_table.clear()
        self.stats_table.setRowCount(len(rows))
        self.stats_table.setColumnCount(len(headers))
        self.stats_table.setHorizontalHeaderLabels(headers)
        self.stats_table.setVerticalHeaderLabels(row_labels)
        for i, line in enumerate(rows):
            for j, value in enumerate(line):
                self.stats_table.setItem(i, j, QTableWidgetItem(str(round(value, 5))))

    def fill_in_table(self):
        """Switch the table between "per contraction" (one row per beat) and "statistics" (min, max, mean ...)."""
        if self.curr_table == "stats" or self.curr_table is None:
            beat_numbers = [str(i + 1) for i in range(self.number_of_beats)]
            self.show_table(self.metric_headers(), beat_numbers, self.per_contraction_data)
            self.contraction_button.setDisabled(True)
            self.stats_button.setEnabled(True)
            self.curr_table = "contractions"
        else:
            self.show_table(self.metric_headers() + [self.signal_header()], metrics.STATISTICS, self.stats_data)
            self.contraction_button.setEnabled(True)
            self.stats_button.setDisabled(True)
            self.curr_table = "stats"

    def ask_save_path(self, file_format, ending):
        """Ask where to save a "txt" or "csv" file; returns the path, or "" if the user pressed Cancel.

        ending  what comes after the name of the recording in the suggested name, for example "_beat_2".
        """
        # splitext cuts off the old extension: "Ms.407.txt" -> "Ms.407"; then we add our own ending
        suggested_name = os.path.splitext(self.file_name)[0] + ending + "." + file_format
        file_filter = "Text Files (*.txt)" if file_format == "txt" else "CSV Files (*.csv)"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", suggested_name, file_filter)
        return file_path

    def export_table(self, file_format):
        """Save the table that is shown now ("contractions" or "stats") as "txt" or "csv"."""
        # two different tables need two different names, so one file doesn't replace the other
        if self.curr_table == "contractions":
            ending = "_results_table_beats"
        else:
            ending = "_results_table_statistics"
        file_path = self.ask_save_path(file_format, ending)
        if not file_path:
            return
        if self.curr_table == "contractions":
            # beats are numbered from 1 in both file formats
            tables.write_table(file_path, ["Beat #"] + self.metric_headers(),
                               [i + 1 for i in range(self.number_of_beats)], self.per_contraction_data, file_format)
        else:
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
        stats_rows.append(["Frequency [Hz]", metrics.frequency(self.x_data, self.minima_indices)])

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
        indices = metrics.beat_range(self.minima_indices, self.curr_peak)
        tables.write_xy(file_path, self.x_data[indices], self.y_data[indices], file_format)

    def export_beat_excel(self):
        """Save the beat shown in the plot as an Excel file; the second sheet shows the finished steps."""
        file_path = ask_excel_path(self, self.file_name, f"_beat_{self.curr_peak}")
        if not file_path:  # the user pressed Cancel
            return

        signal_title = "Force [nN]" if self.unit == "nN" else "Deflection [nm]"
        beat_rows = [["Time [s]", signal_title]]  # the first row: the titles
        indices = metrics.beat_range(self.minima_indices, self.curr_peak)  # the points of this beat only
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
        """Plot the current beat alone, its time starting at 0, with the area under it filled."""
        self.canvas.axis.clear()
        label = "Force" if self.unit == "nN" else "Deflection"
        self.canvas.draw_template(f"Peak #{self.curr_peak} Overview", x_label="Time [s]",
                                  y_label=f"{label} [{self.unit}]")
        indices = metrics.beat_range(self.minima_indices, self.curr_peak)
        peak_x = self.x_data[indices] - self.x_data[indices][0]      # time from the start of this beat
        peak_y = self.y_data[indices]
        self.canvas.axis.plot(peak_x, peak_y, label="Contraction", color="#a80314")
        self.canvas.axis.fill_between(peak_x, peak_y, color="#d3c5fc")
        self.canvas.axis.legend()
        self.canvas.draw()
