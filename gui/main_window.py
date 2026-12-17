"""MainWindow: choose the mode, load a recording, process it step by step and open the analysis.

The window only asks the user for values and shows results; the calculations are in core/, the file writing in
export/.
"""
import numpy as np
from PyQt5.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QMainWindow, QMessageBox, QPushButton,
                             QRadioButton, QVBoxLayout, QWidget, QGroupBox, QScrollArea)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core import detection, file_io, preprocessing
from export import tables
from gui.analysis_window import AnalysisWindow
from gui.dialogs import show_error
from gui.plot_canvas import PlotCanvas

NORMALISE = "normalise"
BASELINE = "baseline"
EXTREMA = "extrema"
CALIBRATE = "calibrate"
ANALYSE = "analyse"


def unit_of(force_mode):
    """The unit of the signal: nN after calibration (Force mode), nm otherwise (Deflection mode)."""
    return "nN" if force_mode else "nm"


class MainWindow(QMainWindow):
    """The main window: choose the mode, load a recording, process it step by step and open the analysis."""

    def __init__(self):
        """Create the data containers and all widgets, then build the layout in init_ui()."""
        super().__init__()

        # the recording: time [s] and signal [nm or nN]; replaced by every processing step
        self.x_data = np.array([])
        self.y_data = np.array([])
        # every finished step puts one state on the end of this list; Undo takes the last one off
        self.history = []
        # an untouched copy of the signal, exactly as it was in the file
        self.raw_y_data = np.array([])
        # the mode chosen before loading: True = Force, False = Deflection
        self.raw_force_mode = False
        # positions (indices into x_data / y_data) of the found minima and maxima
        self.minima_indices = detection.empty_indices()
        self.maxima_indices = detection.empty_indices()

        self.next_step = None

        # ---- mode
        self.radio_d = QRadioButton("Deflection", self)
        self.radio_f = QRadioButton("Force", self)
        # ---- plot
        self.canvas = PlotCanvas(parent=self)
        self.toolbar = NavigationToolbar(self.canvas, self)  # zoom / pan / save buttons of Matplotlib
        # ---- file
        self.load_data_button = QPushButton("Load Data", self)
        self.data_format_button = QPushButton("Data Format", self)
        self.restart_button = QPushButton("Restart", self)
        # ---- processing: one button per step
        self.normalise_button = QPushButton("Normalise to zero", self)
        self.baseline_button = QPushButton("Remove background", self)
        self.extrema_button = QPushButton("Find extrema", self)
        self.calibrate_button = QPushButton("Calibrate", self)
        self.savgol_button = QPushButton("Savitzky–Golay filter", self)
        self.undo_button = QPushButton("Undo", self)
        self.reset_button = QPushButton("Reset processing", self)
        # ---- results and export
        self.analyse_data_button = QPushButton("Analyse Data", self)
        self.export_as_txt_button = QPushButton("Export data as txt", self)
        self.export_as_csv_button = QPushButton("Export data as csv", self)

        self.init_ui()

    def init_ui(self):
        """Side panel on the left, plot on the right; starting enabled / disabled state; button connections."""
        self.setGeometry(300, 150, 1300, 750)  # x, y, width, height on the screen
        self.setWindowTitle("CardioMyoLyser")
        self.setStyleSheet("font-family: Arial; font-size: 18px;")

        plot_column = QVBoxLayout()
        plot_column.addWidget(self.toolbar)
        plot_column.addWidget(self.canvas)

        main_row = QHBoxLayout()
        main_row.addWidget(self.build_side_panel())
        main_row.addLayout(plot_column, 1)          # 1 = the plot takes all the remaining width

        central_widget = QWidget()
        central_widget.setLayout(main_row)
        self.setCentralWidget(central_widget)

        # before a file is loaded there is nothing to process, filter or export
        self.update_step_buttons()
        self.savgol_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.export_as_csv_button.setDisabled(True)

        self.canvas.draw_template()

        # signal -> slot: when the button is clicked, the method is called
        self.load_data_button.clicked.connect(self.load_data)
        self.data_format_button.clicked.connect(self.show_data_format)
        self.restart_button.clicked.connect(self.restart)
        self.normalise_button.clicked.connect(self.normalise_to_zero)
        self.baseline_button.clicked.connect(self.remove_background)
        self.extrema_button.clicked.connect(self.find_extrema)
        self.calibrate_button.clicked.connect(self.calibrate)
        self.savgol_button.clicked.connect(self.apply_savgol)
        self.analyse_data_button.clicked.connect(self.analyse_data)
        self.export_as_txt_button.clicked.connect(lambda: self.export_data("txt"))
        self.export_as_csv_button.clicked.connect(lambda: self.export_data("csv"))
        self.undo_button.clicked.connect(self.undo)
        self.reset_button.clicked.connect(self.reset_processing)

    def build_side_panel(self):
        """Put all groups of buttons under each other and return them inside a scroll area."""
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(self.make_group("File", [
            self.load_data_button, self.data_format_button, self.restart_button]))
        panel_layout.addWidget(self.make_group("Mode", [
            self.radio_d, self.radio_f]))
        panel_layout.addWidget(self.make_group("Processing", [
            self.normalise_button, self.baseline_button, self.extrema_button, self.calibrate_button,
            self.savgol_button, self.undo_button, self.reset_button]))
        panel_layout.addWidget(self.make_group("Results", [
            self.analyse_data_button]))
        panel_layout.addWidget(self.make_group("Export", [
            self.export_as_txt_button, self.export_as_csv_button]))
        panel_layout.addStretch(1)                  # empty space at the bottom, so the groups stay at the top

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)             # the panel follows the width of the scroll area
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)      # scroll only up and down
        scroll.setFixedWidth(270)
        return scroll

    def make_group(self, title, widgets):
        """Return a frame with a title and the given widgets under each other."""
        box = QGroupBox(title)
        box_layout = QVBoxLayout(box)
        for widget in widgets:
            box_layout.addWidget(widget)
        return box

    def update_step_buttons(self):
        """Enable only the button of the next step; all the other step buttons are disabled."""
        self.normalise_button.setEnabled(self.next_step == NORMALISE)
        self.baseline_button.setEnabled(self.next_step == BASELINE)
        self.extrema_button.setEnabled(self.next_step == EXTREMA)
        self.calibrate_button.setEnabled(self.next_step == CALIBRATE)
        self.analyse_data_button.setEnabled(self.next_step == ANALYSE)
        self.undo_button.setEnabled(len(self.history) > 0)
        # next_step is None only when no file is loaded, and then there is nothing to reset
        self.reset_button.setEnabled(self.next_step is not None)

    def plot_data(self, show_extrema=False):
        """Redraw the whole signal; with show_extrema=True also the found minima (blue) and maxima (green)."""
        self.canvas.axis.clear()

        y_label = ""
        if self.radio_d.isChecked():
            y_label = "Deflection [nm]"
        elif self.radio_f.isChecked():
            y_label = "Force [nN]"

        self.canvas.draw_template(
            title="CardioMyoLyser - Cardiomyocyte Contractions",
            x_label="Time[s]",
            y_label=y_label,
            grid=True,
            linestyle="--"
        )
        self.canvas.axis.plot(self.x_data, self.y_data, color="#a80314", label="Contractions")

        if show_extrema:
            self.canvas.axis.plot(self.x_data[self.minima_indices], self.y_data[self.minima_indices], 'bo',
                                  label="Minima")
            self.canvas.axis.plot(self.x_data[self.maxima_indices], self.y_data[self.maxima_indices], 'go',
                                  label="Maxima")

        self.canvas.axis.legend()
        self.canvas.draw()          # nothing appears on screen until draw() is called

    def show_error(self, text):
        """Show an error dialog on top of this window."""
        show_error(text, self)

    def ask(self, title, text):
        """Ask OK / Retry / Cancel; returns the button that was pressed."""
        return QMessageBox.question(self, title, text, QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel)

    def load_data(self):
        """Ask for a .txt file, read it (core/file_io.py) and plot it."""
        if not (self.radio_d.isChecked() or self.radio_f.isChecked()):
            self.show_error("Select mode first")
            return

        file_path, _ = QFileDialog.getOpenFileName(self, "Open Data File", "", "Text Files (*.txt)")
        if not file_path:            # the user pressed Cancel: not an error, just do nothing
            return

        try:
            x_values, y_values = file_io.read_recording(file_path)
        except ValueError as error:
            self.show_error(str(error))
            return

        self.x_data = np.array(x_values, dtype=float)
        self.y_data = np.array(y_values, dtype=float)
        # .copy() makes a second, independent array, so the processing steps can't change it
        self.raw_y_data = self.y_data.copy()
        # remember the mode, because Calibrate switches it to Force
        self.raw_force_mode = self.radio_f.isChecked()
        self.minima_indices = detection.empty_indices()      # extrema of a previous file are no longer valid
        self.maxima_indices = detection.empty_indices()

        self.plot_data()

        self.history.clear()  # a new recording: nothing to undo yet
        self.next_step = NORMALISE
        self.update_step_buttons()
        self.radio_f.setDisabled(True)
        self.radio_d.setDisabled(True)
        self.load_data_button.setDisabled(True)
        self.savgol_button.setEnabled(True)
        self.export_as_txt_button.setEnabled(True)
        self.export_as_csv_button.setEnabled(True)

    def show_data_format(self):
        """Explain in a message box which file format load_data() expects."""
        message = (
            "Expected Data Format:\n\n"
            "1. The file should be a plain text file (.txt).\n"
            "2. The first two tokens (words/numbers) are assumed to be headers or metadata.\n"
            "3. Following the headers, the data values must be numeric and in alternating order:\n"
            " - Even-indexed values (starting from the third token) are x-axis data (time in seconds).\n"
            " - Odd-indexed values are y-axis data (deflection in nm)."
        )
        QMessageBox.information(self, "Data Format Information", message)

    def calibrate(self):
        """Multiply the signal by a calibration factor (deflection [nm] -> force [nN]); OK keeps it,
        Retry asks again, Cancel undoes it."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        uncalibrated = self.y_data
        while True:
            factor = self.get_float_value("Set calibration parameter", "Enter calibration parameter",
                                          minimum=0.000001, decimals=6)
            if factor is None:
                return
            self.y_data = preprocessing.calibrate(uncalibrated, factor)
            self.radio_f.setChecked(True)
            self.plot_data(show_extrema=True)

            response = self.ask("Calibration Setting", "Proceed with current calibration value?")
            if response == QMessageBox.Ok:
                break
            # Retry and Cancel: back to the uncalibrated signal
            self.y_data = uncalibrated
            self.radio_d.setChecked(True)
            self.plot_data(show_extrema=True)
            if response != QMessageBox.Retry:
                return

        self.save_state(before)  # the step is finished, so keep the photograph
        self.next_step = ANALYSE
        self.update_step_buttons()

    def normalise_to_zero(self):
        """Shift the signal down so that its lowest point is 0."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        self.y_data = preprocessing.normalise_to_zero(self.y_data)
        self.plot_data()
        self.save_state(before)  # the step is finished, so keep the photograph
        self.next_step = BASELINE
        self.update_step_buttons()

    def find_extrema(self):
        """Ask for a prominence, find the minima and maxima (core/detection.py) and show them."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        while True:
            prominence = self.get_float_value("Set Prominence", "Enter prominence value")
            if prominence is None:
                self.restore_state(before)  # the step was not finished: put everything back
                return

            self.minima_indices, self.maxima_indices = detection.find_extrema(self.y_data, prominence)
            if self.maxima_indices.size == 0 or self.minima_indices.size == 0:
                self.show_error("No extrema were found. Try another prominence value.")
                self.restore_state(before)  # the step was not finished: put everything back
                return

            self.plot_data(show_extrema=True)
            response = self.ask("Prominence Setting", "Proceed with current prominence value?")
            if response == QMessageBox.Ok:
                break
            elif response == QMessageBox.Retry:
                continue
            else:
                self.restore_state(before)  # the step was not finished: put everything back
                return

        if not detection.extrema_are_valid(self.minima_indices, self.maxima_indices):
            self.show_error("Not an appropriate number of extrema! Try using another prominence value.")
            self.restore_state(before)  # the step was not finished: put everything back
            return

        self.save_state(before)  # the step is finished, so keep the photograph
        self.savgol_button.setDisabled(True)      # filtering now would move the found extrema
        if self.radio_f.isChecked():              # data loaded as force: no calibration needed
            self.next_step = ANALYSE
        else:
            self.next_step = CALIBRATE
        self.update_step_buttons()

    def remove_background(self):
        """Fit a polynomial baseline of the chosen order, show it, and subtract it on OK."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        while True:
            poly_order = self.get_int_value("Polynomial Order Setting", "Set the polynomial order", maximum=20)
            if poly_order is None:
                return
            bl = preprocessing.polynomial_baseline(self.y_data, poly_order)
            self.canvas.axis.plot(self.x_data, bl)      # draw the baseline on top of the signal as a preview
            self.canvas.draw()
            response = self.ask("Baseline Setting", "Proceed with current polynomial order?")
            if response == QMessageBox.Ok:
                break
            self.plot_data()                       # remove the preview line
            if response != QMessageBox.Retry:
                return

        self.y_data = self.y_data - bl
        self.plot_data()
        self.save_state(before)  # the step is finished, so keep the photograph
        self.next_step = EXTREMA
        self.update_step_buttons()

    def get_float_value(self, title, prompt, minimum=0.0, decimals=3):
        """Ask for a decimal number; returns it, or None if the user pressed Cancel."""
        value, ok = QInputDialog.getDouble(self, title, prompt, decimals=decimals, min=minimum, value=1.0)
        return value if ok else None

    def get_int_value(self, title, prompt, minimum=0, maximum=100):
        """Ask for a whole number; returns it, or None if the user pressed Cancel."""
        value, ok = QInputDialog.getInt(self, title, prompt, min=minimum, max=maximum)
        return value if ok else None

    def apply_savgol(self):
        """Smooth the signal with a Savitzky-Golay filter; OK keeps it (and disables the button),
        Retry asks for new values, Cancel restores the signal."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        unfiltered = self.y_data
        while True:
            window_length = self.get_int_value("Window Length Setting", "Set the window length value",
                                               minimum=1, maximum=10001)
            if window_length is None:
                return
            poly_order = self.get_int_value("Polynomial Order Setting", "Set the polynomial order", maximum=20)
            if poly_order is None:
                return

            try:
                self.y_data = preprocessing.savitzky_golay(unfiltered, window_length, poly_order)
            except ValueError as error:
                self.show_error(str(error))
                return
            self.plot_data()

            response = self.ask("Confirmation", "Proceed with current changes?")
            if response == QMessageBox.Ok:
                self.savgol_button.setDisabled(True)
                self.save_state(before)  # the step is finished, so keep the photograph
                self.update_step_buttons()  # makes Undo active
                return
            self.y_data = unfiltered
            self.plot_data()
            if response != QMessageBox.Retry:
                return

    def analyse_data(self):
        """Open the analysis window for the current signal and extrema."""
        self.analyse_data_button.setDisabled(True)
        self.analysis_window = AnalysisWindow(
            x_data=self.x_data,
            y_data=self.y_data,
            maxima_indices=self.maxima_indices,
            minima_indices=self.minima_indices,
            unit=unit_of(self.radio_f.isChecked()),
        )
        self.analysis_window.show()
        # when the analysis window closes, "Analyse Data" can be pressed again
        self.analysis_window.analysis_closed.connect(self.update_step_buttons)

    def export_data(self, file_format):
        """Save the current (processed) signal as two columns, file_format "txt" or "csv"."""
        file_filter = "Text Files (*.txt)" if file_format == "txt" else "CSV Files (*.csv)"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", "", file_filter)
        if not file_path:            # the user pressed Cancel: not an error
            return
        tables.write_xy(file_path, self.x_data, self.y_data, file_format)

    def restart(self):
        """Go back to the starting state: no data, only the mode and "Load Data" available."""
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.minima_indices = detection.empty_indices()
        self.maxima_indices = detection.empty_indices()
        self.raw_y_data = np.array([])  # the new line: forget the original signal too
        self.history.clear()  # no recording: nothing left to undo
        self.next_step = None
        self.update_step_buttons()
        self.load_data_button.setEnabled(True)
        self.savgol_button.setDisabled(True)
        self.radio_f.setEnabled(True)
        self.radio_d.setEnabled(True)
        self.export_as_csv_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.canvas.axis.clear()
        self.canvas.draw_template()
        self.canvas.draw()

    def get_state(self):
        """Return everything that a processing step can change, as a dictionary."""
        return {
            # .copy() makes an independent array, so later steps can't change the photograph
            "y_data": self.y_data.copy(),
            "minima": self.minima_indices.copy(),
            "maxima": self.maxima_indices.copy(),
            "next_step": self.next_step,
            "force_mode": self.radio_f.isChecked(),  # True = Force, False = Deflection
            "filter_available": self.savgol_button.isEnabled(),  # can the filter still be used?
        }

    def save_state(self, state):
        """Keep a photograph. Called only when a step is really finished."""
        self.history.append(state)

    def restore_state(self, state):
        """Put back everything that is stored in the photograph."""
        # the data
        self.y_data = state["y_data"]
        self.minima_indices = state["minima"]
        self.maxima_indices = state["maxima"]
        self.next_step = state["next_step"]

        # the mode (selecting one radio button unselects the other)
        if state["force_mode"]:
            self.radio_f.setChecked(True)
        else:
            self.radio_d.setChecked(True)

        # the buttons
        self.savgol_button.setEnabled(state["filter_available"])
        self.update_step_buttons()

        # the plot: draw the points only if there are any
        has_extrema = self.minima_indices.size > 0
        self.plot_data(show_extrema=has_extrema)

    def undo(self):
        """Take the last photograph off the list and restore it."""
        if len(self.history) == 0:  # nothing to undo
            return
        last_state = self.history.pop()  # pop() removes the last item and returns it
        self.restore_state(last_state)

    def reset_processing(self):
        """Go back to the signal as it was just after loading."""
        # the original signal; we take a copy again, so the raw data itself always stays untouched
        self.y_data = self.raw_y_data.copy()

        # the extrema belong to the processed signal, so remove them
        self.minima_indices = detection.empty_indices()
        self.maxima_indices = detection.empty_indices()

        # the mode that was chosen before loading
        if self.raw_force_mode:
            self.radio_f.setChecked(True)
        else:
            self.radio_d.setChecked(True)

        # start again from the first step, with nothing to undo
        self.history.clear()
        self.next_step = NORMALISE
        self.savgol_button.setEnabled(True)
        self.update_step_buttons()

        # draw the original signal without points
        self.plot_data()