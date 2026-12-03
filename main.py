"""
CardioMyoLyser – narzędzie do analizy skurczów kardiomiocytów hiPSC-CMs

Autor: Ihor Mokrytskyi
Opiekun naukowy: dr Michał Sarna
Rok: 2025
Instytucja: Uniwersytet Jagielloński, Wydział Biochemii, Biofizyki i Biotechnologii
Kierunek: Bioinformatyka

Opis:
--------
CardioMyoLyser to interaktywna aplikacja graficzna służąca do analizy sygnałów kurczliwości
komórek mięśnia sercowego pochodzących z ludzkich indukowanych pluripotentnych komórek macierzystych (hiPSC-CMs),
zarejestrowanych za pomocą mikroskopii sił atomowych (AFM).

Główne funkcjonalności:
-------------------------
- Wczytywanie danych z plików tekstowych (.txt) zawierających pomiary czas–ugięcie.
- Wybór trybu analizy: „Deflection” (ugięcie belki) lub „Force” (siła skurczu).
- Wieloetapowa obróbka sygnału: normalizacja, korekcja tła, wykrywanie ekstremów, filtracja (Savitzky–Golay).
- Kalibracja krzywej deflection → force przy użyciu zadanego współczynnika konwersji.
- Automatyczna analiza cykli skurcz–rozkurcz: obliczanie amplitudy, czasu trwania, szybkości narastania i opadania, AUC.
- Generowanie statystyk zbiorczych.
- Eksport wyników do plików CSV i TXT.

Wymagania:
-----------
- Python 3.x
- PyQt5
- NumPy
- SciPy
- peakutils
- Matplotlib

Uwaga dotycząca kalibracji:
----------------------------
Podczas pracy w trybie „Deflection” dane przedstawiają ugięcie belki sondy AFM, które nie jest miarą siły.
Aby uzyskać wartości siły (tryb „Force”), należy przeprowadzić kalibrację, czyli przemnożyć dane przez współczynnik
wynikający ze stałej sprężystości belki i ustawień detektora (zgodnie z prawem Hooke’a: F = k·Δx).
Wartość kalibracji może być różna dla różnych pomiarów, w zależności od użytej sondy i warunków eksperymentalnych.

Licencja:
----------
Oprogramowanie stworzone na potrzeby pracy licencjackiej. Do użytku akademickiego i badawczego.

------------------------------------------------------------------------------------------------------------------
Day 1 (HeartBeat plan): docstrings and comments added; every corrected mistake is marked with "# FIX n:".
The numbers match the list of mistakes sent with this file.

How the program works, in short
-------------------------------
MainWindow       one window: load a file, then click ONE button whose text changes after every step:
                 "Normalise to zero" -> "Remove background" -> "Find extrema" -> "Calibrate" -> (Analyse Data)
                 The signal (self.y_data) is changed IN PLACE by each step; there is no undo, only Restart.
AnalysisWindow   one beat = from one minimum to the next minimum, with the maximum in between.
                 Shows a table of 7 metrics per beat, a statistics summary and a plot of one beat at a time.
"""
from PyQt5.QtCore import pyqtSignal, QSize, Qt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, QFileDialog,
                             QMessageBox, QVBoxLayout, QHBoxLayout, QErrorMessage, QInputDialog,
                             QTableWidget, QTableWidgetItem, QRadioButton, QLabel)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib import pyplot as plt
from scipy.signal import find_peaks
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid
from peakutils import baseline
import numpy as np
import sys
import csv


def show_error(text, parent=None):
    """Show a modal error dialog with `text`.

    FIX 1: this was a method of MainWindow only, but AnalysisWindow also calls show_error()
    (when a file dialog is cancelled) and crashed with AttributeError. As a plain function both windows can use it.
    """
    error_dialog = QErrorMessage(parent)
    error_dialog.showMessage(text)
    error_dialog.setWindowTitle("Error")
    error_dialog.exec_()


def unit_of(force_mode):
    """The unit of the signal: nN after calibration (Force mode), nm otherwise (Deflection mode)."""
    return "nN" if force_mode else "nm"


class PlotCanvas(FigureCanvas):
    """A Matplotlib figure that can be placed inside a Qt window like any other widget."""

    def __init__(self, parent=None):
        """Create the figure with one set of axes (self.axis) and attach it to `parent`."""
        plt.style.use("ggplot")              # grey background with a white grid, for every plot of the program
        self.figure = Figure(figsize=(8, 6))
        self.axis = self.figure.add_subplot(111)    # 1 row, 1 column, first (and only) plot
        super().__init__(self.figure)
        self.setParent(parent)

    def draw_template(self, title="CardioMyoLyser - Cardiomyocyte Contractions", x_label="x-axis", y_label="y-axis",
                      grid=True, linestyle="--"):
        """Put the title, the axis labels and the grid on the (usually freshly cleared) axes."""
        self.axis.set_title(title)
        self.axis.set_xlabel(x_label)
        self.axis.set_ylabel(y_label)
        self.axis.grid(grid, linestyle=linestyle)


class MainWindow(QMainWindow):
    """The main window: choose the mode, load a recording, process it step by step and open the analysis."""

    def __init__(self):
        """Create the data containers and all widgets, then build the layout in init_ui()."""
        super().__init__()

        # the recording: time [s] and signal [nm or nN]; changed in place by every processing step
        self.x_data = np.array([])
        self.y_data = np.array([])
        # positions (indices into x_data / y_data) of the found minima and maxima
        self.minima_indices = np.array([], dtype=int)
        self.maxima_indices = np.array([], dtype=int)

        self.mode_label = QLabel("Mode:", self)
        self.radio_d = QRadioButton("Deflection", self)
        self.radio_f = QRadioButton("Force", self)
        self.canvas = PlotCanvas(parent=self)
        self.restart_button = QPushButton("Restart", self)
        self.load_data_button = QPushButton("Load Data", self)
        self.data_format_button = QPushButton("Data Format", self)
        # one button for four steps: its text says which step comes next (see normalise_button_controller)
        self.normalise_button = QPushButton("Normalise to zero", self)
        self.analyse_data_button = QPushButton("Analyse Data", self)
        self.savgol_button = QPushButton("Apply Savitzky–Golay filter", self)
        self.toolbar = NavigationToolbar(self.canvas, self)     # zoom / pan / save buttons of Matplotlib
        self.export_as_txt_button = QPushButton("Export data as txt")
        self.export_as_csv_button = QPushButton("Export data as csv")

        self.init_ui()

    def init_ui(self):
        """Arrange the widgets, set the starting enabled / disabled state and connect the buttons."""
        self.setGeometry(500, 250, 1000, 700)       # x, y, width, height on the screen
        self.setWindowTitle("CardioMyoLyser")

        # before a file is loaded only the mode, "Load Data" and "Data Format" make sense
        self.normalise_button.setDisabled(True)
        self.analyse_data_button.setDisabled(True)
        self.savgol_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.export_as_csv_button.setDisabled(True)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # one vertical column (vbox) of rows; each hbox is one row of widgets side by side
        vbox = QVBoxLayout()
        hbox1 = QHBoxLayout()
        hbox2 = QHBoxLayout()
        hbox3 = QHBoxLayout()
        hbox4 = QHBoxLayout()

        hbox1.addWidget(self.mode_label)
        hbox1.addWidget(self.radio_d)
        hbox1.addWidget(self.radio_f)
        vbox.addLayout(hbox1)
        vbox.addWidget(self.toolbar)
        vbox.addWidget(self.canvas)
        vbox.addWidget(self.restart_button)
        hbox2.addWidget(self.load_data_button)
        hbox2.addWidget(self.data_format_button)
        hbox3.addWidget(self.normalise_button)
        hbox3.addWidget(self.analyse_data_button)
        hbox4.addWidget(self.export_as_txt_button)
        hbox4.addWidget(self.export_as_csv_button)
        vbox.addLayout(hbox2)
        vbox.addLayout(hbox3)
        vbox.addWidget(self.savgol_button)
        vbox.addLayout(hbox4)

        central_widget.setLayout(vbox)
        self.setStyleSheet("font-family: Arial; font-size: 18px;")

        self.canvas.draw_template()

        # signal -> slot: when the button is clicked, the method is called
        self.load_data_button.clicked.connect(self.load_data)
        self.data_format_button.clicked.connect(self.show_data_format)
        self.normalise_button.clicked.connect(self.normalise_button_controller)
        self.analyse_data_button.clicked.connect(self.analyse_data)
        self.savgol_button.clicked.connect(self.apply_savgol)
        self.restart_button.clicked.connect(self.restart)
        self.export_as_txt_button.clicked.connect(self.export_as_txt)
        self.export_as_csv_button.clicked.connect(self.export_as_csv)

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
            self.canvas.axis.plot(self.x_minima, self.y_minima, 'bo', label="Minima")
            self.canvas.axis.plot(self.x_maxima, self.y_maxima, 'go', label="Maxima")

        self.canvas.axis.legend()
        self.canvas.draw()          # nothing appears on screen until draw() is called

    def show_error(self, text):
        """Show an error dialog on top of this window (kept so the rest of the class can stay unchanged)."""
        show_error(text, self)

    def _update_extrema_points(self):
        """Copy the time / signal values of the found minima and maxima, for plot_data(show_extrema=True).

        (New helper: the same four lines were repeated four times in calibrate() and find_extrema().)
        """
        self.y_minima = self.y_data[self.minima_indices]
        self.x_minima = self.x_data[self.minima_indices]
        self.y_maxima = self.y_data[self.maxima_indices]
        self.x_maxima = self.x_data[self.maxima_indices]

    def load_data(self):
        """Ask for a .txt file, read time and signal from it and plot it.

        File format: the first two words are a header ("s nm"), after that time and signal alternate.
        """
        if not (self.radio_d.isChecked() or self.radio_f.isChecked()):
            self.show_error("Select mode first")
            return

        self.analyse_data_button.setDisabled(True)
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Data File", "", "Text Files (*.txt)", options=options)
        if not file_path:            # the user pressed Cancel: not an error, just do nothing
            return

        try:
            with open(file_path, "r") as file:
                raw_data = file.read().split()       # all words of the file, in order
        # FIX 2: other reading problems (no permission, a file in another text encoding) crashed the program;
        # only FileNotFoundError was caught.
        except (OSError, UnicodeDecodeError) as error:
            self.show_error(f"The file could not be read: {error}")
            return

        x_values = []
        y_values = []
        # word 0 and 1 are the header; from word 2 on: even position = time, odd position = signal
        for i in range(2, len(raw_data)):
            try:
                number = float(raw_data[i])
                if i % 2 == 0:
                    x_values.append(number)
                else:
                    y_values.append(number)
            except ValueError:
                self.show_error(f"Invalid value in the file: {raw_data[i]!r}")
                return

        # FIX 3: a file with an odd number of values (a time without its signal) or no values at all
        # produced x and y of different lengths and crashed later in plot_data / normalise_to_zero.
        if len(y_values) < len(x_values):
            x_values = x_values[:len(y_values)]
        if len(x_values) < 3:
            self.show_error("The file contains no data (or almost none).")
            return

        # FIX 4: the new data was written into self.x_data / self.y_data before checking it, so a bad file
        # left half-filled Python lists behind. Now the data is only kept once it is complete.
        # (dtype=float also makes sure that the in-place operations below, like -= and *=, work.)
        self.x_data = np.array(x_values, dtype=float)
        self.y_data = np.array(y_values, dtype=float)
        self.minima_indices = np.array([], dtype=int)      # extrema of a previous file are no longer valid
        self.maxima_indices = np.array([], dtype=int)

        self.plot_data()

        self.normalise_button.setEnabled(True)
        self.radio_f.setDisabled(True)
        self.radio_d.setDisabled(True)
        self.load_data_button.setDisabled(True)
        self.savgol_button.setEnabled(True)
        self.export_as_txt_button.setEnabled(True)
        self.export_as_csv_button.setEnabled(True)

        self.normalise_button.setText("Normalise to zero")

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

    def normalise_button_controller(self):
        """Run the step whose name is currently written on the multi-purpose button."""
        if self.normalise_button.text() == "Normalise to zero":
            self.normalise_to_zero()
        elif self.normalise_button.text() == "Find extrema":
            self.find_extrema()
        elif self.normalise_button.text() == "Remove background":
            self.remove_background()
        elif self.normalise_button.text() == "Calibrate":
            self.calibrate()

    def calibrate(self):
        """Multiply the signal by a calibration factor (deflection [nm] -> force [nN]); OK keeps it,
        Retry asks again, Cancel undoes it."""
        while True:
            self.calibrate_param = self.get_float_value("Set calibration parameter", "Enter calibration parameter",
                                                        minimum=0.000001, decimals=6)
            # FIX 5: a factor of 0 was allowed; Retry / Cancel then divided by 0 and the signal became NaN.
            # The minimum is now just above 0 (and 6 decimals, because factors like 0.0523 are common).
            if self.calibrate_param is None:
                return
            self.y_data *= self.calibrate_param
            self._update_extrema_points()
            # FIX 6: the mode was switched to "Force" at the very start of calibrate(), so pressing Cancel
            # left the program in Force mode (axis label "Force [nN]") with uncalibrated data.
            # Now Force is shown only while a factor is applied.
            self.radio_f.setChecked(True)

            self.plot_data(True)

            response = QMessageBox.question(
                self,
                "Calibration Setting",
                "Proceed with current calibration value?",
                QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel
            )

            if response == QMessageBox.Ok:
                break
            # Retry and Cancel: undo the multiplication first
            self.y_data /= self.calibrate_param
            self.radio_d.setChecked(True)
            self._update_extrema_points()
            self.plot_data(show_extrema=True)
            if response == QMessageBox.Retry:
                continue
            return

        self.normalise_button.setDisabled(True)
        self.analyse_data_button.setEnabled(True)

    def normalise_to_zero(self):
        """Shift the signal down so that its lowest point is 0."""
        min_value = np.min(self.y_data)
        self.y_data -= min_value
        self.normalise_button.setText("Remove background")
        self.plot_data()

    def find_extrema(self):
        """Ask for a prominence, find the minima and maxima with find_peaks and show them.

        One beat = minimum -> maximum -> next minimum, so after trimming there must be one maximum less than
        there are minima.
        """
        while True:
            prominence = self.get_float_value("Set Prominence", "Enter prominence value")
            if prominence is None:
                return

            # minima of the signal are the peaks of the upside-down signal
            y_inverted = self.y_data * -1
            self.minima_indices, _ = find_peaks(y_inverted, prominence=prominence, distance=5)
            self.maxima_indices, _ = find_peaks(self.y_data, prominence=prominence, distance=5)

            # FIX 7: this check was `not (maxima.any() and minima.any())`. .any() asks "is any VALUE non-zero",
            # not "is the array non-empty", so a single extremum at index 0 counted as "nothing found".
            # .size counts the elements.
            if self.maxima_indices.size == 0 or self.minima_indices.size == 0:
                self.show_error("No extrema were found. Try another prominence value.")
                return

            # a beat must start and end with a minimum: drop a maximum before the first / after the last minimum
            if self.maxima_indices[0] < self.minima_indices[0]:
                self.maxima_indices = self.maxima_indices[1:]

            # FIX 8: if the only maximum was removed just above, maxima_indices[-1] crashed with IndexError.
            if self.maxima_indices.size and self.maxima_indices[-1] > self.minima_indices[-1]:
                self.maxima_indices = self.maxima_indices[:-1]

            self._update_extrema_points()
            self.plot_data(show_extrema=True)

            response = QMessageBox.question(
                self,
                "Prominence Setting",
                "Proceed with current prominence value?",
                QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel
            )

            if response == QMessageBox.Ok:
                break
            elif response == QMessageBox.Retry:
                continue
            else:
                return

        # FIX 9: also require at least one complete beat (2 minima + 1 maximum); with 1 minimum and 0 maxima the
        # count check passed and the analysis window crashed.
        if self.maxima_indices.shape[0] != self.minima_indices.shape[0] - 1 or self.maxima_indices.size == 0:
            self.show_error("Not an appropriate number of extrema! Try using another prominence value.")
            return
        # NOTE (not changed, week 5 of the plan): the count is checked, but not that minima and maxima really
        # alternate (min, max, min, max ...). Two maxima between the same two minima can still slip through.

        self.normalise_button.setText("Calibrate")
        self.savgol_button.setDisabled(True)      # filtering now would move the found extrema
        if self.radio_f.isChecked():              # data loaded as force: no calibration needed
            self.normalise_button.setDisabled(True)
            self.analyse_data_button.setEnabled(True)

    def remove_background(self):
        """Fit a polynomial baseline (peakutils) of the chosen order, show it, and subtract it on OK."""
        while True:
            poly_order = self.get_int_value("Polynomial Order Setting", "Set the polynomial order", maximum=20)
            # FIX 10: Cancel returns None, which was passed on to baseline(deg=None) and crashed.
            if poly_order is None:
                return
            bl = baseline(self.y_data, deg=poly_order)
            self.canvas.axis.plot(self.x_data, bl)      # draw the baseline on top of the signal as a preview
            self.canvas.draw()
            response = QMessageBox.question(
                self,
                "Baseline Setting",
                "Proceed with current polynomial order?",
                QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel
            )

            if response == QMessageBox.Ok:
                break
            elif response == QMessageBox.Retry:
                self.plot_data()        # remove the preview line
                continue
            else:
                self.plot_data()
                return

        self.y_data -= bl
        self.plot_data()
        self.normalise_button.setText("Find extrema")

    def get_float_value(self, title, prompt, minimum=0.0, decimals=3):
        """Ask for a decimal number; returns it, or None if the user pressed Cancel."""
        value, ok = QInputDialog.getDouble(
            self, title, prompt, decimals=decimals, min=minimum, value=1.0
        )
        return value if ok else None

    def apply_savgol(self):
        """Smooth the signal with a Savitzky-Golay filter; OK keeps it (and disables the button),
        Retry asks for new values, Cancel restores the signal."""
        while True:
            window_length = self.get_int_value("Window Length Setting", "Set the window length value",
                                               minimum=1, maximum=10001)
            if window_length is None:
                return

            poly_order = self.get_int_value("Polynomial Order Setting", "Set the polynomial order", maximum=20)
            if poly_order is None:
                return

            if window_length <= poly_order:
                self.show_error("Window length must be greater than polyorder!")
                return

            y_copy = self.y_data.copy()           # kept so that Retry / Cancel can undo the filter
            # FIX 11: a window longer than the recording made savgol_filter raise ValueError and the program crash.
            try:
                self.y_data = savgol_filter(self.y_data, window_length, poly_order)
            except ValueError as error:
                self.show_error(f"The filter could not be applied: {error}")
                return
            self.plot_data()
            response = QMessageBox.question(self, "Confirmation", "Proceed with current changes?",
                                            QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel)

            if response == QMessageBox.Ok:
                # FIX 12: this line stood after the if/elif/else, where it could never run (every branch ends
                # with break or continue), so the button was never disabled and the filter could be applied
                # again and again.
                self.savgol_button.setDisabled(True)
                break
            elif response == QMessageBox.Retry:
                self.y_data = y_copy
                self.plot_data()
                continue
            else:
                self.y_data = y_copy
                self.plot_data()
                break

    def get_int_value(self, title, prompt, minimum=0, maximum=100):
        """Ask for a whole number; returns it, or None if the user pressed Cancel.

        FIX 13: the limits were fixed at 0-100 for every question, so a Savitzky-Golay window longer than
        100 samples could not be chosen. Each question now passes its own limits.
        """
        value, ok = QInputDialog.getInt(
            self, title, prompt, min=minimum, max=maximum
        )
        return value if ok else None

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
        self.analysis_window.analysis_closed.connect(lambda: self.analyse_data_button.setEnabled(True))

    def export_as_txt(self):
        """Save the current (processed) signal as two columns in a .txt file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", "", "Text Files (*.txt)", options=options)
        # FIX 14: pressing Cancel in the save dialog showed an error "File wasn't selected". Cancelling is the
        # user's choice, not an error, so now nothing happens (same in the other export methods).
        if not file_path:
            return
        with open(file=file_path, mode="w", newline="") as file:
            file.write("x   y")
            file.write("\n")
            for i in range(self.x_data.shape[0]):
                file.write(f"{self.x_data[i]}")
                file.write("    ")
                file.write(f"{self.y_data[i]}")
                file.write("\n")

    def export_as_csv(self):
        """Save the current (processed) signal as a two-column .csv file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", "", "CSV Files (*.csv)", options=options)
        if not file_path:
            return
        with open(file=file_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["x", "y"])
            for i in range(self.x_data.shape[0]):
                writer.writerow([self.x_data[i], self.y_data[i]])

    def restart(self):
        """Go back to the starting state: no data, only the mode and "Load Data" available."""
        # FIX 15: the old data, extrema and button text were kept after Restart, so e.g. exporting or the next
        # steps could still work on the previous recording. Everything is now cleared.
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.minima_indices = np.array([], dtype=int)
        self.maxima_indices = np.array([], dtype=int)
        self.normalise_button.setText("Normalise to zero")
        self.load_data_button.setEnabled(True)
        self.normalise_button.setDisabled(True)
        self.savgol_button.setDisabled(True)
        self.analyse_data_button.setDisabled(True)
        self.radio_f.setEnabled(True)
        self.radio_d.setEnabled(True)
        self.export_as_csv_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.canvas.axis.clear()
        self.canvas.draw_template()
        self.canvas.draw()


class AnalysisWindow(QWidget):
    """Results of one recording: metrics of every beat, a statistics summary and a viewer for single beats.

    Beat i goes from minimum i to minimum i+1, with maximum i in between.
    """

    analysis_closed = pyqtSignal()      # sent to the main window when this window is closed

    def __init__(self, x_data, y_data, minima_indices, maxima_indices, unit="nN"):
        """Keep the data, create the widgets and the result arrays, then build the layout in init_ui().

        unit  "nN" (calibrated, Force mode) or "nm" (Deflection mode), used in the column titles.
        """
        super().__init__()
        self.setWindowTitle("Data Analysis")
        self.unit = unit

        self.freq_label = QLabel("", self)
        self.contraction_button = QPushButton("Per Contraction", self)
        self.stats_button = QPushButton("Statistics Summary", self)
        self.stats_table = QTableWidget(self)
        self.export_txt_button = QPushButton("Export table as txt", self)
        self.export_css_button = QPushButton("Export table as csv", self)
        self.prev_button = QPushButton("Prev", self)
        self.next_button = QPushButton("Next", self)
        self.curr_peak = 1                  # number of the beat shown in the plot (counted from 1)
        self.canvas = PlotCanvas(parent=self)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.export_peak_txt = QPushButton("Export data as txt", self)
        self.export_peak_csv = QPushButton("Export data as csv", self)

        # FIX 16: .view() shares the memory with the main window's arrays, so any later change there
        # (for example *= during a new calibration) silently changed the numbers in this window too.
        # .copy() gives this window its own data.
        self.x_data = x_data.copy()
        self.y_data = y_data.copy()
        self.minima_indices = minima_indices.copy()
        self.maxima_indices = maxima_indices.copy()
        self.number_of_beats = self.minima_indices.shape[0] - 1

        # one row per beat, 7 columns: amplitude, rise, fall, duration, AUC, rise slope, fall slope
        self.per_contraction_data = np.zeros((self.number_of_beats, 7))
        # 5 rows (min, max, mean, SD, median) x 8 columns (the 7 metrics + the whole signal)
        self.stats_data = np.zeros((5, 8))
        self.curr_table = None              # which table is shown: None, "contractions" or "stats"

        self.resize(QSize(750, 1000))

        self.init_ui()

    def metric_headers(self):
        """Column titles of the 7 metrics, in the unit of the signal.

        FIX 17: the titles always said nN, also for uncalibrated deflection data (nm), and the AUC unit was
        written "nF*s" instead of "nN*s".
        """
        u = self.unit
        return [f"Amplitude [{u}]", "Rise Time [s]", "Fall Time [s]", "Duration [s]", f"AUC [{u}*s]",
                f"Rise Slope [{u}/s]", f"Fall Slope [{u}/s]"]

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
        hbox_prev_next.addWidget(self.prev_button)
        hbox_prev_next.addWidget(self.next_button)
        hbox_export_graph.addWidget(self.export_peak_txt)
        hbox_export_graph.addWidget(self.export_peak_csv)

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

        self.calc_freq()
        self.fill_in_table()

        self.prev_next_controller()         # FIX 18 (see prev_next_controller): correct state from the start
        self.export_txt_button.clicked.connect(self.export_txt)
        self.export_css_button.clicked.connect(self.export_csv)
        # both buttons toggle between the two tables; only the one for the hidden table is enabled
        self.stats_button.clicked.connect(self.fill_in_table)
        self.contraction_button.clicked.connect(self.fill_in_table)
        self.next_button.clicked.connect(self.next_clicked)
        self.prev_button.clicked.connect(self.prev_clicked)
        self.export_peak_csv.clicked.connect(self.export_graph_csv)
        self.export_peak_txt.clicked.connect(self.export_graph_txt)

    def calc_freq(self):
        """Beat frequency: number of beats divided by the time from the first to the last minimum."""
        t0 = self.x_data[self.minima_indices[0]]
        t = self.x_data[self.minima_indices[-1]]
        freq = self.number_of_beats / (t - t0)
        self.freq_label.setText(f"Frequency: f = {freq:.2f} [Hz]")
        self.freq_label.setAlignment(Qt.AlignLeft)

    def current_peak_range(self):
        """Indices of the shown beat, from its first minimum up to AND including the next minimum.

        FIX 19: the plot included the closing minimum (end + 1) but the exports stopped one point earlier,
        so the exported beat was not the same as the one on the screen.
        """
        start = self.minima_indices[self.curr_peak - 1]
        end = self.minima_indices[self.curr_peak]
        return range(start, end + 1)

    def export_graph_txt(self):
        """Save the beat shown in the plot (time, signal) as a .txt file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", "", "Text Files (*.txt)", options=options)
        if not file_path:           # FIX 1 / 14: Cancel used to call a missing method and crash
            return
        x_data = [self.x_data[i] for i in self.current_peak_range()]
        y_data = [self.y_data[i] for i in self.current_peak_range()]
        with open(file=file_path, mode="w", newline="") as file:
            file.write("x   y")
            file.write("\n")
            for i in range(len(x_data)):
                file.write(f"{x_data[i]}")
                file.write("    ")
                file.write(f"{y_data[i]}")
                file.write("\n")

    def export_graph_csv(self):
        """Save the beat shown in the plot (time, signal) as a .csv file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", "", "CSV Files (*.csv)", options=options)
        if not file_path:
            return
        x_data = [self.x_data[i] for i in self.current_peak_range()]
        y_data = [self.y_data[i] for i in self.current_peak_range()]
        with open(file=file_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["x", "y"])
            for i in range(len(x_data)):
                writer.writerow([x_data[i], y_data[i]])

    def export_txt(self):
        """Save the table that is shown now as .txt."""
        self.export("txt")

    def export_csv(self):
        """Save the table that is shown now as .csv."""
        self.export("csv")

    def fill_in_table(self):
        """Switch the table between "per contraction" (one row per beat) and "statistics" (min, max, mean ...)."""
        if self.curr_table == "stats" or self.curr_table is None:
            self.stats_table.clear()
            self.stats_table.setRowCount(self.number_of_beats)
            self.stats_table.setColumnCount(7)
            self.stats_table.setHorizontalHeaderLabels(self.metric_headers())
            self.calc_per_contr_date()
            self.contraction_button.setDisabled(True)
            self.stats_button.setEnabled(True)
            for i in range(self.number_of_beats):
                for j in range(7):
                    item = QTableWidgetItem(str(round(self.per_contraction_data[i][j], 5)))
                    self.stats_table.setItem(i, j, item)
            self.curr_table = "contractions"
        elif self.curr_table == "contractions":
            self.stats_table.clear()
            self.stats_table.setRowCount(5)
            self.stats_table.setColumnCount(8)
            self.stats_table.setHorizontalHeaderLabels(self.metric_headers() + [self.signal_header()])
            self.stats_table.setVerticalHeaderLabels(["Min", "Max", "Mean", "SD", "Median"])
            self.calc_stats()
            for i in range(5):
                for j in range(8):
                    item = QTableWidgetItem(str(round(self.stats_data[i][j], 5)))
                    self.stats_table.setItem(i, j, item)
            self.contraction_button.setEnabled(True)
            self.stats_button.setDisabled(True)
            self.curr_table = "stats"

    def signal_header(self):
        """Title of the 8th statistics column.

        FIX 20: it was called "Force [nN]", but it summarises EVERY sample of the signal (including the resting
        parts between beats), not the force of the contractions - that is the Amplitude column. The new title
        says what it really is.
        """
        return f"Whole signal [{self.unit}]"

    def closeEvent(self, event):
        """Ask before closing; tell the main window when the window really closes."""
        if QMessageBox.question(self, "Confirm", "Do you want to close the window?",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.analysis_closed.emit()
            event.accept()
        else:
            event.ignore()

    def calc_per_contr_date(self):
        """Compute all 7 metrics of every beat into self.per_contraction_data."""
        self.calc_ampl()
        self.calc_rise()
        self.calc_fall()
        self.calc_dur()
        self.calc_auc()
        self.calc_rise_slope()
        self.calc_fall_slope()

    def calc_rise(self):
        """Rise time [s]: from the starting minimum to the maximum of each beat (column 1)."""
        for i in range(self.number_of_beats):
            end = self.maxima_indices[i]
            start = self.minima_indices[i]
            self.per_contraction_data[i][1] = self.x_data[end] - self.x_data[start]

    def calc_fall(self):
        """Fall time [s]: from the maximum to the next minimum (column 2)."""
        for i in range(self.number_of_beats):
            end = self.minima_indices[i + 1]
            start = self.maxima_indices[i]
            self.per_contraction_data[i][2] = self.x_data[end] - self.x_data[start]

    def calc_ampl(self):
        """Amplitude: the signal value at the maximum of each beat (column 0).

        NOTE (not changed, week 5 of the plan): this is the height above ZERO, not above the beat's own
        starting level. It is only right if the baseline removal brought the resting level exactly to 0.
        """
        for i in range(self.number_of_beats):
            self.per_contraction_data[i][0] = self.y_data[self.maxima_indices[i]]

    def calc_dur(self):
        """Duration [s]: from one minimum to the next (column 3)."""
        for i in range(self.number_of_beats):
            self.per_contraction_data[i][3] = self.x_data[self.minima_indices[i + 1]] - self.x_data[
                self.minima_indices[i]]

    def calc_auc(self):
        """Area under the curve (trapezoid rule) from one minimum to the next (column 4).

        FIX 21: the slice [start:end] stopped one sample before the closing minimum, so the last small strip
        of every beat was missing from the area. [start:end + 1] includes it.
        NOTE (not changed, week 5): like the amplitude, the area is measured down to 0, not to the beat's baseline.
        """
        for i in range(self.number_of_beats):
            x = self.x_data[self.minima_indices[i]:self.minima_indices[i + 1] + 1]
            y = self.y_data[self.minima_indices[i]:self.minima_indices[i + 1] + 1]
            area = trapezoid(y, x)
            self.per_contraction_data[i][4] = area

    def calc_rise_slope(self):
        """Mean rise slope: (signal at maximum - signal at minimum) / rise time (column 5)."""
        for i in range(self.number_of_beats):
            start = self.minima_indices[i]
            end = self.maxima_indices[i]
            self.per_contraction_data[i][5] = ((self.y_data[end] - self.y_data[start]) /
                                               (self.x_data[end] - self.x_data[start]))

    def calc_fall_slope(self):
        """Mean fall slope: (signal at next minimum - signal at maximum) / fall time; negative (column 6)."""
        for i in range(self.number_of_beats):
            end = self.minima_indices[i + 1]
            start = self.maxima_indices[i]
            self.per_contraction_data[i][6] = ((self.y_data[end] - self.y_data[start]) /
                                               (self.x_data[end] - self.x_data[start]))

    def export(self, file_format):
        """Save the table that is shown now ("contractions" or "stats") as "txt" or "csv"."""
        options = QFileDialog.Options()
        file_path = ""

        if file_format == "txt":
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save file", "", "Text Files (*.txt)", options=options)
        elif file_format == "csv":
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save file", "", "CSV Files (*.csv)", options=options)

        # FIX 22: the error "No file was selected." was attached to the wrong `if`: it appeared when no table
        # was shown, and NOT when the dialog was cancelled. A cancelled dialog now simply does nothing.
        if not file_path:
            return

        if self.curr_table == "contractions":
            headers = ["Beat #"] + self.metric_headers()

            with open(file=file_path, mode="w", newline='') as file:
                if file_format == "txt":
                    for header in headers:
                        file.write(f"{header:^20}")
                    file.write("\n")
                    for i, line in enumerate(self.per_contraction_data):
                        # FIX 23: the txt file numbered the beats from 0, the csv file and the plot from 1.
                        file.write(f"{i + 1:^20}")
                        for entry in line:
                            file.write(f"{entry:^20.5f}")
                        file.write("\n")
                elif file_format == "csv":
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    for i, line in enumerate(self.per_contraction_data):
                        rounded_line = [round(_, 5) for _ in line]
                        writer.writerow([i + 1] + rounded_line)
        elif self.curr_table == "stats":
            column_headers = [""] + self.metric_headers() + [self.signal_header()]
            row_headers = ["Min", "Max", "Mean", "SD", "Median"]
            with open(file=file_path, mode="w", newline='') as file:
                if file_format == "txt":
                    for header in column_headers:
                        file.write(f"{header:^20}")
                    file.write("\n")
                    for i, line in enumerate(self.stats_data):
                        file.write(f"{row_headers[i]:^20}")
                        for entry in line:
                            file.write(f"{entry:^20.5f}")
                        file.write("\n")
                elif file_format == "csv":
                    writer = csv.writer(file)
                    writer.writerow(column_headers)
                    for i, line in enumerate(self.stats_data):
                        rounded_line = [round(_, 5) for _ in line]
                        rounded_line.insert(0, row_headers[i])
                        writer.writerow(rounded_line)

    def calc_stats(self):
        """Min, max, mean, SD and median of each metric over all beats; column 8 = all samples of the signal."""
        self.curr_table = "stats"

        for i in range(8):
            # FIX 24: there was an `elif i == 8:` branch here that could never run (i only goes from 0 to 7).
            if i < 7:
                values = self.per_contraction_data[:, i]      # column i = metric i of every beat
            else:
                values = self.y_data                          # column 7 = the whole signal (see signal_header)
            self.stats_data[0][i] = np.min(values)
            self.stats_data[1][i] = np.max(values)
            self.stats_data[2][i] = np.mean(values)
            # FIX 25: np.std() without ddof gives the POPULATION standard deviation (divides by n).
            # Beats are a sample, so the usual SD divides by n - 1 (ddof=1). With only one beat no SD exists: NaN.
            self.stats_data[3][i] = np.std(values, ddof=1) if len(values) > 1 else np.nan
            self.stats_data[4][i] = np.median(values)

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
        """Enable "Prev" unless the first beat is shown, and "Next" unless the last beat is shown.

        FIX 18: the old version was a chain of if / elif on four special cases. Only the FIRST matching case
        ran, so with 2 beats (where beat 2 is both "min + 1" and "max") "Next" stayed enabled on the last beat,
        and clicking it crashed with IndexError. With 1 beat "Next" was enabled from the start (same crash).
        The variables were also called `min` and `max`, which hides Python's built-in min() and max().
        """
        self.prev_button.setEnabled(self.curr_peak > 1)
        self.next_button.setEnabled(self.curr_peak < self.number_of_beats)

    def draw_peak(self):
        """Plot the current beat alone, its time starting at 0, with the area under it filled."""
        self.canvas.axis.clear()
        # FIX 26: the y label was always "Deflection[nm]", also for calibrated force data.
        label = "Force" if self.unit == "nN" else "Deflection"
        self.canvas.draw_template(f"Peak #{self.curr_peak} Overview", x_label="Time [s]",
                                  y_label=f"{label} [{self.unit}]")
        indices = self.current_peak_range()
        peak_y = [self.y_data[_] for _ in indices]
        peak_x = [self.x_data[_] for _ in indices]
        min_x = min(peak_x)
        peak_x = [_ - min_x for _ in peak_x]       # time from the start of this beat
        self.canvas.axis.plot(peak_x, peak_y, label="Contraction", color="#a80314")
        self.canvas.axis.fill_between(peak_x, peak_y, color="#d3c5fc")
        self.canvas.axis.legend()
        self.canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    main_window = MainWindow()
    main_window.show()
    sys.exit(app.exec_())        # start Qt's event loop; the program waits for clicks until the window closes
