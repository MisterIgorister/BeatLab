"""MainWindow: load a recording, choose its mode, process it step by step and open the analysis.

The window only asks the user for values and shows results; the calculations are in core/, the file writing in
export/.
"""
import os

import numpy as np
import qtawesome as qta
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (QAction, QDockWidget, QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
                             QMainWindow, QMessageBox, QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget,
                             QGroupBox, QScrollArea, QListWidget)
from PyQt5.QtCore import QSettings, QSize, Qt, QTimer
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core import detection, file_io, preprocessing, steps
from core.models import Beats
from export import excel, tables
from gui.analysis_window import AnalysisWindow
from gui.dialogs import ask_excel_path, ask_mode, show_error
from gui.plot_canvas import PlotCanvas

# the folder gui/icons; __file__ is the path of this file
ICONS_FOLDER = os.path.join(os.path.dirname(__file__), "icons")

NORMALISE = "normalise"
BASELINE = "baseline"
EXTREMA = "extrema"
CALIBRATE = "calibrate"
ANALYSE = "analyse"


def unit_of(force_mode):
    """The unit of the signal: nN after calibration (Force mode), nm otherwise (Deflection mode)."""
    return "nN" if force_mode else "nm"


class MainWindow(QMainWindow):
    """The main window: load a recording, choose its mode, process it step by step and open the analysis."""

    def __init__(self):
        """Create the data containers and all widgets, then build the layout in init_ui()."""
        super().__init__()

        # the recording: time [s] and signal [nm or nN]; replaced by every processing step
        self.x_data = np.array([])
        self.y_data = np.array([])
        # every finished step puts one state on the end of this list; Undo takes the last one off
        self.history = []
        # states that were undone; Redo takes the last one off this list
        self.redo_list = []
        # the photograph made just after loading; Reset processing goes back to it
        self.loaded_state = None
        # the applied beats (onsets, peaks, ends), or None before "Apply beats" was pressed
        self.beats = None
        # the settings used for the applied beats: (prominence, k, rest window), or None
        self.beat_settings = None

        self.next_step = None
        self.file_name = ""  # the name of the loaded file
        # the two names say where the settings are kept: organisation and program
        self.settings = QSettings("BeatLab", "CardioMyoLyser")
        self.done_steps = []  # the finished steps, each one is a pair (name, values)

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
        self.extrema_button = QPushButton("Apply beats", self)
        self.calibrate_button = QPushButton("Calibrate", self)
        self.savgol_button = QPushButton("Savitzky–Golay filter", self)
        self.undo_button = QPushButton("Undo", self)
        self.redo_button = QPushButton("Redo", self)
        self.reset_button = QPushButton("Reset processing", self)
        # ---- results and export
        self.analyse_data_button = QPushButton("Analyse Data", self)
        self.export_as_txt_button = QPushButton("Export data as txt", self)
        self.export_as_csv_button = QPushButton("Export data as csv", self)
        self.export_excel_button = QPushButton("Export data as Excel", self)
        # ---- settings
        self.order_spin = QSpinBox(self)
        self.order_spin.setRange(0, 20)  # the smallest and the largest order
        self.order_spin.setValue(2)  # the order at the start
        # change the number with the arrows or the mouse wheel, not by typing;
        # a box for typing would keep Ctrl+Z for its own text, and our Undo would not work
        self.order_spin.lineEdit().setReadOnly(True)
        self.prominence_spin = QDoubleSpinBox(self)
        self.prominence_spin.setDecimals(3)  # three digits after the decimal point
        self.prominence_spin.setRange(0.001, 1000000)
        self.prominence_spin.setValue(1)
        # small steps for small numbers, big steps for big numbers (100 -> 110, but 1.0 -> 1.1)
        self.prominence_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        self.suggest_button = QPushButton("Suggest", self)
        self.k_spin = QDoubleSpinBox(self)
        self.k_spin.setDecimals(1)  # one digit after the decimal point: 3.0, 3.5 ...
        self.k_spin.setRange(0.0, 20.0)
        self.k_spin.setSingleStep(0.5)  # one click on the arrow: 3.0 -> 3.5
        self.k_spin.setValue(3.0)  # the usual choice: 3 x the noise
        # arrows or mouse wheel only, the same as in the background box (Ctrl+Z stays with our Undo)
        self.k_spin.lineEdit().setReadOnly(True)
        self.rest_spin = QDoubleSpinBox(self)
        self.rest_spin.setDecimals(2)  # two digits after the decimal point: 0.30 s
        self.rest_spin.setRange(0.00, 10.0)  # from 0.02 s (fast hearts) to 10 s
        self.rest_spin.setSingleStep(0.05)  # one click on the arrow: 0.30 -> 0.35
        self.rest_spin.setValue(detection.REST_TIME)  # 0.3 s at the start
        self.rest_spin.lineEdit().setReadOnly(True)  # arrows or mouse wheel only, like k
        self.window_spin = QSpinBox(self)
        self.window_spin.setRange(3, 9999)
        self.window_spin.setSingleStep(2)  # one click on the arrow: 11 -> 13, so the number stays odd
        self.window_spin.setValue(11)
        self.filter_order_spin = QSpinBox(self)
        self.filter_order_spin.setRange(0, 20)
        self.filter_order_spin.setValue(3)
        # arrows or mouse wheel only, the same as in the background box
        self.filter_order_spin.lineEdit().setReadOnly(True)
        # ---- log and status bar
        self.log_list = QListWidget(self)
        self.log_list.setFocusPolicy(Qt.NoFocus)  # the list is only for reading
        self.info_label = QLabel("No recording loaded", self)

        # a list of pairs: (menu item, its button)
        self.linked_actions = []

        self.init_ui()

    def init_ui(self):
        """Side panel on the left, plot on the right; starting enabled / disabled state; button connections."""
        self.setGeometry(300, 150, 1300, 750)  # x, y, width, height on the screen
        self.setWindowTitle("CardioMyoLyser")
        self.setAcceptDrops(True)  # files can be dragged into the window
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

        self.build_settings_panel()
        self.build_log_panel()
        self.build_menu_bar()
        self.build_action_bar()  # after the menus, because it uses their actions

        # before a file is loaded there is nothing to process, filter or export
        self.savgol_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.export_as_csv_button.setDisabled(True)
        self.export_excel_button.setDisabled(True)
        self.update_step_buttons()  # last: the menus copy the final state of the buttons

        self.canvas.draw_template()

        # signal -> slot: when the button is clicked, the method is called
        self.load_data_button.clicked.connect(self.load_data)
        self.data_format_button.clicked.connect(self.show_data_format)
        self.restart_button.clicked.connect(self.restart)
        # "clicked" comes only from the user; setChecked() in our code doesn't send it
        self.radio_d.clicked.connect(self.change_mode)
        self.radio_f.clicked.connect(self.change_mode)
        self.normalise_button.clicked.connect(self.normalise_to_zero)
        self.baseline_button.clicked.connect(self.remove_background)
        self.extrema_button.clicked.connect(self.apply_beats)
        self.calibrate_button.clicked.connect(self.calibrate)
        self.savgol_button.clicked.connect(self.apply_savgol)
        self.analyse_data_button.clicked.connect(self.analyse_data)
        self.export_as_txt_button.clicked.connect(lambda: self.export_data("txt"))
        self.export_as_csv_button.clicked.connect(lambda: self.export_data("csv"))
        self.export_excel_button.clicked.connect(self.export_excel)
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.reset_button.clicked.connect(self.reset_processing)
        self.suggest_button.clicked.connect(self.suggest_prominence)
        # Enter in the box: the cursor leaves the box, so Ctrl+Z works for our Undo again
        self.prominence_spin.lineEdit().returnPressed.connect(self.setFocus)
        # Enter in the window box: the cursor leaves it, so Ctrl+Z works for our Undo
        self.window_spin.lineEdit().returnPressed.connect(self.setFocus)
        # a new order: draw the dashed line again
        self.order_spin.valueChanged.connect(self.show_baseline_preview)
        # a new value in one of the three boxes: show a new preview of the beats
        self.prominence_spin.valueChanged.connect(self.beat_settings_changed)
        self.k_spin.valueChanged.connect(self.beat_settings_changed)
        self.rest_spin.valueChanged.connect(self.beat_settings_changed)

    def build_side_panel(self):
        """Put all groups of buttons under each other and return them inside a scroll area."""
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(self.make_group("File", [
            self.load_data_button, self.data_format_button, self.restart_button]))
        panel_layout.addWidget(self.make_group("Processing", [
            self.normalise_button, self.baseline_button, self.extrema_button, self.calibrate_button,
            self.savgol_button, self.undo_button, self.redo_button, self.reset_button]))
        panel_layout.addWidget(self.make_group("Results", [
            self.analyse_data_button]))
        panel_layout.addWidget(self.make_group("Export", [
            self.export_as_txt_button, self.export_as_csv_button, self.export_excel_button]))
        panel_layout.addStretch(1)                  # empty space at the bottom, so the groups stay at the top

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)             # the panel follows the width of the scroll area
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)      # scroll only up and down
        scroll.setFixedWidth(270)
        return scroll

    def build_settings_panel(self):
        """Create the panel on the right with the settings of the processing steps."""
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(self.make_group("Mode", [
            self.radio_d, self.radio_f]))
        # a frame with the title "Background": a text and the number box under it
        panel_layout.addWidget(self.make_group("Background", [
            QLabel("Polynomial order"), self.order_spin]))
        panel_layout.addWidget(self.make_group("Extrema", [
            QLabel("Prominence"), self.prominence_spin, self.suggest_button]))
        panel_layout.addWidget(self.make_group("Beat onset", [
            QLabel("Noise factor k"), self.k_spin,
            QLabel("Rest window (s)"), self.rest_spin]))
        panel_layout.addWidget(self.make_group("Savitzky–Golay filter", [
            QLabel("Window length (points)"), self.window_spin,
            QLabel("Polynomial order"), self.filter_order_spin]))
        panel_layout.addStretch(1)  # empty space at the bottom

        dock = QDockWidget("Settings", self)  # the text is the title of the panel
        dock.setWidget(panel)  # put our panel inside
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)  # it can't be moved, closed or detached
        self.addDockWidget(Qt.RightDockWidgetArea, dock)  # attach it to the right edge

    def build_log_panel(self):
        """Create the processing log at the bottom and the status bar under it."""
        dock = QDockWidget("Processing log", self)
        dock.setWidget(self.log_list)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)  # it can't be moved or closed
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        # the bottom right corner belongs to Settings, so that panel keeps its full height
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.resizeDocks([dock], [130], Qt.Vertical)  # the log is 130 pixels high
        # statusBar() already exists in every QMainWindow; this text stays on its right side
        self.statusBar().addPermanentWidget(self.info_label)

    def update_log(self):
        """Write all finished steps into the log again."""
        self.log_list.clear()
        for number, step in enumerate(self.done_steps, start=1):  # enumerate counts: 1, 2, 3...
            self.log_list.addItem(f"{number}. {steps.step_text(step)}")
        self.log_list.scrollToBottom()  # the newest step is always visible

    def add_step(self, name, values):
        """Remember a finished step and show it in the log and in the status bar."""
        step = (name, values)
        self.done_steps.append(step)
        self.update_log()
        self.statusBar().showMessage("Done: " + steps.step_text(step), 8000)  # 8000 ms = 8 seconds

    def make_group(self, title, widgets):
        """Return a frame with a title and the given widgets under each other."""
        box = QGroupBox(title)
        box_layout = QVBoxLayout(box)
        for widget in widgets:
            box_layout.addWidget(widget)
        return box

    def make_action(self, text, button, shortcut=None):
        """Create a menu item that does the same as the given button; the shortcut is optional."""
        action = QAction(text, self)
        # choosing the menu item "presses" the button (no brackets after click: we pass the function itself)
        action.triggered.connect(button.click)
        # only some actions have a shortcut, for example "Ctrl+O"
        if shortcut is not None:
            action.setShortcut(shortcut)
        # remember the pair, so update_actions() can find it later
        self.linked_actions.append((action, button))
        return action

    def update_step_buttons(self):
        """Enable only the button of the next step; all the other step buttons are disabled."""
        self.normalise_button.setEnabled(self.next_step == NORMALISE)
        self.baseline_button.setEnabled(self.next_step == BASELINE)
        self.extrema_button.setEnabled(self.can_apply_beats())
        self.suggest_button.setEnabled(self.beat_step_reached())
        self.calibrate_button.setEnabled(self.next_step == CALIBRATE)
        self.analyse_data_button.setEnabled(self.next_step == ANALYSE)
        # the mode can be changed only when a recording is open and no step was done yet
        mode_can_change = self.next_step is not None and len(self.done_steps) == 0
        self.radio_d.setEnabled(mode_can_change)
        self.radio_f.setEnabled(mode_can_change)
        self.undo_button.setEnabled(len(self.history) > 0)
        self.redo_button.setEnabled(len(self.redo_list) > 0)
        # next_step is None only when no file is loaded, and then there is nothing to reset
        self.reset_button.setEnabled(self.next_step is not None)
        self.update_actions()  # the menu items copy the state of the buttons

    def plot_data(self):
        """Redraw the whole signal, the applied beats (filled markers) and the preview of new beats (empty markers)."""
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

        # the applied beats: filled markers
        if self.beats is not None:
            self.plot_points(self.beats.onsets, "^", "orange", "Onsets", filled=True)
            self.plot_points(self.beats.peaks, "o", "green", "Peaks", filled=True)
            self.plot_points(self.beats.ends, "v", "purple", "Ends", filled=True)

        # the preview: empty markers, only when the boxes show other values than the applied ones
        preview = self.get_preview()
        if preview is not None:
            peaks, beats, dropped, message = preview  # take the four items apart
            self.plot_points(peaks, "o", "green", "Peaks (preview)", filled=False)
            if beats is not None:
                self.plot_points(beats.onsets, "^", "orange", "Onsets (preview)", filled=False)
                self.plot_points(beats.ends, "v", "purple", "Ends (preview)", filled=False)
                message += ". Press Apply beats to keep them."
            if dropped:  # the left-out peaks get a red cross
                # dropped holds pairs (time, reason); searchsorted finds the index of each time in x_data
                left_out = np.searchsorted(self.x_data, [time for time, reason in dropped])
                self.plot_points(left_out, "x", "red", "Left out (preview)", filled=True)
            self.statusBar().showMessage("Preview: " + message)

        self.canvas.axis.legend()
        self.canvas.draw()          # nothing appears on screen until draw() is called

    def plot_points(self, indices, marker, color, label, filled):
        """Mark some points of the signal; filled=False draws only the outline of each marker."""
        face = color if filled else "none"  # "none": the inside of the marker stays empty
        self.canvas.axis.plot(self.x_data[indices], self.y_data[indices], marker, color=color,
                              markerfacecolor=face, linestyle="none", label=label)

    def show_error(self, text):
        """Show an error dialog on top of this window."""
        show_error(text, self)

    def ask(self, title, text):
        """Ask OK / Retry / Cancel; returns the button that was pressed."""
        return QMessageBox.question(self, title, text, QMessageBox.Ok | QMessageBox.Retry | QMessageBox.Cancel)

    def load_data(self):
        """Ask for a file and open it."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Data File", "", "Data Files (*.txt *.csv *.xlsx)")
        if file_path:  # empty when the user pressed Cancel
            self.open_file(file_path)

    def open_file(self, file_path):
        """Read a file and show it; an exported file opens at the step where it was saved."""
        # a file can be dropped at any time, so check first that nothing is open
        if self.next_step is not None:
            self.show_error("A recording is already open. Click Restart first.")
            return

        try:
            x_values, y_values, lines = file_io.read_recording(file_path)
            info = steps.read_info(lines, len(x_values))
        except ValueError as error:
            self.show_error(str(error))
            return

        # the mode: an exported file knows its own, for a raw recording we ask the user
        mode = info["mode"]
        if mode not in ("Deflection", "Force"):
            mode = ask_mode(self)
        if not mode:  # the user pressed Cancel: nothing was opened
            return
        if mode == "Force":  # selecting one radio button unselects the other
            self.radio_f.setChecked(True)
        else:
            self.radio_d.setChecked(True)

        # the data
        self.x_data = np.array(x_values, dtype=float)
        self.y_data = np.array(y_values, dtype=float)
        self.done_steps = info["steps"]
        self.beats = None
        self.beat_settings = None
        if len(info["peaks"]) > 0:  # the file has applied beats
            onsets = np.array(info["onsets"], dtype=int)
            levels = np.array(info["levels"], dtype=float)
            if len(levels) == 0:  # an older file without levels: take the signal at the onsets instead
                levels = self.y_data[onsets]
            self.beats = Beats(onsets=onsets,
                               peaks=np.array(info["peaks"], dtype=int),
                               ends=np.array(info["ends"], dtype=int),
                               levels=levels)
            # the boxes show the values these beats were found with; this happens before next_step is set,
            # so the boxes don't draw a preview yet
            self.set_beat_boxes()
            self.beat_settings = self.get_beat_settings()
        self.next_step = info["next step"]

        # the names: an exported file remembers the name of the original recording
        opened_name = os.path.basename(file_path)  # only the name, without the folders
        self.file_name = info["file"] or opened_name  # "or": if the first one is empty, take the second
        self.info_label.setText(f"{opened_name}  |  {len(self.x_data)} points")

        # the buttons
        self.load_data_button.setDisabled(True)
        self.export_as_txt_button.setEnabled(True)
        self.export_as_csv_button.setEnabled(True)
        self.export_excel_button.setEnabled(True)
        # the filter can be used only once, and only before the beats are applied
        step_names = [name for name, values in self.done_steps]
        filter_used = "Savitzky-Golay filter" in step_names
        self.savgol_button.setEnabled(not filter_used and self.beats is None)

        self.add_recent_file(file_path)
        self.loaded_state = self.get_state()  # photograph of the recording just after loading
        self.reset_processing()  # shows this photograph: plot, log and buttons

    def change_mode(self):
        """The user clicked the other mode in Settings (possible only before the first step)."""
        self.loaded_state = self.get_state()  # Reset processing should keep the new mode
        self.redo_list.clear()  # the undone steps were made in the old mode
        self.plot_data()  # the label of the axis changes: nm or nN
        self.update_step_buttons()  # Redo goes grey

    def show_data_format(self):
        """Explain in a message box which file format the program expects."""
        message = (
            "Expected Data Format:\n\n"
            "1. A text file (.txt or .csv) with one point per line, or the first sheet of an Excel file (.xlsx).\n"
            "2. The first column is the time in seconds, the second one is the signal (nm or nN).\n"
            "3. The columns can be separated by spaces, tabs, commas or semicolons.\n"
            "4. Decimal commas (0,25) are fine, but not in columns separated by commas.\n"
            "5. Header lines above the numbers are skipped.\n\n"
            "A file exported from this program opens at the step where you saved it."
        )
        QMessageBox.information(self, "Data Format Information", message)

    def calibrate(self):
        """Multiply the signal by a calibration factor (deflection [nm] -> force [nN]); OK keeps it,
        Retry asks again, Cancel undoes it."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        uncalibrated = self.y_data
        uncalibrated_beats = self.beats  # remembered for Retry and Cancel
        while True:
            factor = self.get_float_value("Set calibration parameter", "Enter calibration parameter",
                                          minimum=0.000001, decimals=6)
            if factor is None:
                return
            self.y_data = preprocessing.calibrate(uncalibrated, factor)
            self.beats = uncalibrated_beats.scaled(factor)  # the resting levels change with the signal
            self.radio_f.setChecked(True)
            self.plot_data()

            response = self.ask("Calibration Setting", "Proceed with current calibration value?")
            if response == QMessageBox.Ok:
                break
            # Retry and Cancel: back to the uncalibrated signal
            self.y_data = uncalibrated
            self.beats = uncalibrated_beats
            self.radio_d.setChecked(True)
            self.plot_data()
            if response != QMessageBox.Retry:
                return

        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Calibrate", {"factor": factor})
        self.next_step = ANALYSE
        self.update_step_buttons()

    def normalise_to_zero(self):
        """Shift the signal down so that its lowest point is 0."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        self.y_data = preprocessing.normalise_to_zero(self.y_data)
        self.plot_data()
        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Normalise to zero", {})
        self.next_step = BASELINE
        self.update_step_buttons()
        self.show_baseline_preview()  # the next step is the background, so show it

    def beat_step_reached(self):
        """True when the beats can be found: from "Apply beats" on (also after calibration)."""
        return self.next_step in (EXTREMA, CALIBRATE, ANALYSE)

    def get_beat_settings(self):
        """The values of the three beat boxes as one tuple: (prominence, k, rest window)."""
        return self.prominence_spin.value(), self.k_spin.value(), self.rest_spin.value()

    def set_beat_boxes(self):
        """Put the values of the last "Find beats" step into the three boxes (used after opening a file)."""
        for name, values in reversed(self.done_steps):  # reversed: start from the last step
            if name == "Find beats":
                self.prominence_spin.setValue(values["prominence"])
                self.k_spin.setValue(values["k"])
                self.rest_spin.setValue(values["rest window"])
                return

    def get_preview(self):
        """The estimated beats for the values in the boxes: (peaks, beats, dropped, message), or None."""
        if not self.beat_step_reached():  # too early
            return None
        settings = self.get_beat_settings()
        if self.beats is not None and settings == self.beat_settings:  # already applied
            return None
        prominence, k, rest_time = settings  # take the tuple apart
        return detection.estimate_beats(self.x_data, self.y_data, prominence, k, rest_time)

    def beat_settings_changed(self):
        """A value in one of the beat boxes has changed: draw the new preview."""
        if not self.beat_step_reached():
            return
        if self.get_preview() is None:  # the boxes are back at the applied values
            self.statusBar().clearMessage()  # the old "Preview: ..." text would be wrong now
        self.plot_data()
        self.extrema_button.setEnabled(self.can_apply_beats())
        self.update_actions()  # "Apply beats" in the menu follows the button

    def apply_beats(self):
        """Keep the beats of the preview; they replace the beats applied before (if there were any)."""
        self.setFocus()  # the cursor leaves the number box, so Ctrl+Z works for our Undo
        if not self.can_apply_beats():  # nothing new to apply
            return
        before = self.get_state()  # photograph BEFORE the step changes anything
        prominence, k, rest_time = self.get_beat_settings()
        self.beats = self.get_preview()[1]  # the beats of the preview
        self.beat_settings = (prominence, k, rest_time)

        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Find beats", {"prominence": prominence, "k": k, "rest window": rest_time})
        self.savgol_button.setDisabled(True)  # filtering now would move the found beats
        if self.next_step == EXTREMA:  # the first time; later the next step stays as it is
            if self.radio_f.isChecked():  # data loaded as force: no calibration needed
                self.next_step = ANALYSE
            else:
                self.next_step = CALIBRATE
        self.plot_data()
        self.statusBar().showMessage(f"{len(self.beats)} beats applied", 8000)
        self.update_step_buttons()

    def can_apply_beats(self):
        """True when the preview has complete beats and they are not the same as the applied ones."""
        preview = self.get_preview()
        if preview is None:
            return False
        beats = preview[1]  # counting starts at 0, so [1] is the second item: the beats
        if beats is None:  # peaks were found, but no complete beat
            return False
        return self.beats is None or not beats.same_as(self.beats)

    def suggest_prominence(self):
        """Put a suggested prominence into the box; the user can still change it."""
        self.prominence_spin.setValue(detection.suggest_prominence(self.y_data))

    def show_baseline_preview(self):
        """Draw the background as a dashed line; the signal itself does not change."""
        # the preview makes sense only when "Remove background" is the next step
        if self.next_step != BASELINE:
            return
        poly_order = self.order_spin.value()
        baseline = preprocessing.polynomial_baseline(self.y_data, poly_order)

        self.plot_data()  # draw the signal again; this also removes the old dashed line
        self.canvas.axis.plot(self.x_data, baseline, color="black", linestyle="--", label="Background")
        self.canvas.axis.legend()  # make the legend again, so "Background" is in it
        self.canvas.draw()

    def remove_background(self):
        """Fit a polynomial baseline (its order comes from the settings panel) and subtract it."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        poly_order = self.order_spin.value()  # read the number from the box
        baseline = preprocessing.polynomial_baseline(self.y_data, poly_order)
        self.y_data = self.y_data - baseline
        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Remove background", {"polynomial order": poly_order})
        self.next_step = EXTREMA
        # a good first prominence for the new signal; with the starting value 1 the noise would count as beats
        self.prominence_spin.setValue(detection.suggest_prominence(self.y_data))
        self.plot_data()  # draws the signal and the first preview
        self.update_step_buttons()

    def get_float_value(self, title, prompt, minimum=0.0, decimals=3):
        """Ask for a decimal number; returns it, or None if the user pressed Cancel."""
        value, ok = QInputDialog.getDouble(self, title, prompt, decimals=decimals, min=minimum, value=1.0)
        return value if ok else None

    def apply_savgol(self):
        """Smooth the signal with a Savitzky-Golay filter; its values come from the settings panel."""
        before = self.get_state()  # photograph BEFORE the step changes anything
        self.setFocus()  # the cursor leaves the number box, so Ctrl+Z works for our Undo
        window_length = self.window_spin.value()
        poly_order = self.filter_order_spin.value()

        try:
            self.y_data = preprocessing.savitzky_golay(self.y_data, window_length, poly_order)
        except ValueError as error:  # one of the three checks said no
            self.show_error(str(error))  # show its message; the signal has not changed
            return

        self.plot_data()
        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Savitzky-Golay filter", {"window length": window_length, "polynomial order": poly_order})
        self.savgol_button.setDisabled(True)  # the filter can be used only once
        self.update_step_buttons()  # makes Undo active and updates the menus
        self.show_baseline_preview()  # the signal has changed, so its background has too

    def analyse_data(self):
        """Open the analysis window for the current signal and beats."""
        self.analyse_data_button.setDisabled(True)
        self.update_actions()  # "Analyse data" in the menu goes grey too
        self.analysis_window = AnalysisWindow(
            x_data=self.x_data,
            y_data=self.y_data,
            beats=self.beats,
            unit=unit_of(self.radio_f.isChecked()),
            file_name=self.file_name,
            steps_rows=self.get_steps_rows(),
        )
        self.analysis_window.show()
        # when the analysis window closes, "Analyse Data" can be pressed again
        self.analysis_window.analysis_closed.connect(self.update_step_buttons)

    def export_data(self, file_format):
        """Save the current signal as two columns ("txt" or "csv"), with the finished steps above them."""
        file_filter = "Text Files (*.txt)" if file_format == "txt" else "CSV Files (*.csv)"
        # splitext cuts off the old extension: "Ms.407.txt" -> "Ms.407"; then we add our own ending
        suggested_name = os.path.splitext(self.file_name)[0] + "_processed." + file_format
        file_path, _ = QFileDialog.getSaveFileName(self, "Save file", suggested_name, file_filter)
        if not file_path:            # the user pressed Cancel: not an error
            return
        tables.write_xy(file_path, self.x_data, self.y_data, file_format, self.get_info_lines())
        self.statusBar().showMessage("Saved: " + file_path, 8000)

    def get_info_lines(self):
        """Return the lines with "#" for an exported file: mode, next step, finished steps, beats."""
        mode = "Force" if self.radio_f.isChecked() else "Deflection"
        return steps.info_lines(self.file_name, mode, self.next_step, self.done_steps, self.beats)

    def get_steps_rows(self):
        """Return the rows of the Excel sheet "Steps" for the current recording."""
        mode = "Force" if self.radio_f.isChecked() else "Deflection"
        return steps.steps_rows(self.file_name, mode, self.done_steps)

    def export_excel(self):
        """Save the signal as an Excel file, with the finished steps; the program can open it again."""
        file_path = ask_excel_path(self, self.file_name, "_processed")
        if not file_path:  # the user pressed Cancel
            return

        signal_title = "Force [nN]" if self.radio_f.isChecked() else "Deflection [nm]"
        signal_rows = [["Time [s]", signal_title]]  # the first row: the titles
        for x, y in zip(self.x_data, self.y_data):  # zip gives one time and its signal value together
            signal_rows.append([x, y])

        # the sheet "Steps" is for people, "Program data" is for the program: one line in every row
        program_rows = [[line] for line in self.get_info_lines()]

        try:
            excel.write_excel(file_path, [("Signal", signal_rows), ("Steps", self.get_steps_rows()),
                                          ("Program data", program_rows)])
        except OSError as error:  # for example: the file is open in Excel, or the folder is read-only
            self.show_error(f"The file could not be saved: {error}")
            return
        self.statusBar().showMessage("Saved: " + file_path, 8000)

    def restart(self):
        """Go back to the starting state: no data, only "Load Data" available."""
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.beats = None
        self.beat_settings = None
        self.loaded_state = None  # forget the original signal too
        self.history.clear()  # no recording: nothing left to undo
        self.redo_list.clear()  # ... or to redo
        self.next_step = None
        self.done_steps.clear()  # no recording: no finished steps
        self.update_log()
        self.file_name = ""
        self.info_label.setText("No recording loaded")
        self.load_data_button.setEnabled(True)
        self.savgol_button.setDisabled(True)
        self.export_as_csv_button.setDisabled(True)
        self.export_as_txt_button.setDisabled(True)
        self.export_excel_button.setDisabled(True)
        self.update_step_buttons()
        self.canvas.axis.clear()
        self.canvas.draw_template()
        self.canvas.draw()

    def get_state(self):
        """Return everything that a processing step can change, as a dictionary."""
        return {
            # .copy() makes an independent array, so later steps can't change the photograph
            "y_data": self.y_data.copy(),
            "beats": self.beats,  # a Beats is never changed, only replaced, so no copy is needed
            "beat_settings": self.beat_settings,
            "next_step": self.next_step,
            "force_mode": self.radio_f.isChecked(),  # True = Force, False = Deflection
            "filter_available": self.savgol_button.isEnabled(),  # can the filter still be used?
            "done_steps": self.done_steps.copy(),  # the lines of the processing log
        }

    def save_state(self, state):
        """Keep a photograph. Called only when a step is really finished."""
        self.history.append(state)
        self.redo_list.clear()  # a new step: the undone steps are no longer valid

    def restore_state(self, state):
        """Put back everything that is stored in the photograph."""
        # the data
        self.y_data = state["y_data"]
        self.beats = state["beats"]
        self.beat_settings = state["beat_settings"]
        self.next_step = state["next_step"]
        self.done_steps = state["done_steps"].copy()  # a copy, so new steps don't change the photograph
        self.update_log()

        # the mode (selecting one radio button unselects the other)
        if state["force_mode"]:
            self.radio_f.setChecked(True)
        else:
            self.radio_d.setChecked(True)

        # the buttons
        self.savgol_button.setEnabled(state["filter_available"])
        self.update_step_buttons()

        self.plot_data()  # the signal, the applied beats and the preview
        self.show_baseline_preview()  # Undo can bring us back to the background step

    def undo(self):
        """Go back by one finished step."""
        if len(self.history) == 0:  # nothing to undo
            return
        self.redo_list.append(self.get_state())  # photograph of "now", so Redo can come back here
        last_state = self.history.pop()  # pop() removes the last item and returns it
        self.restore_state(last_state)
        self.statusBar().showMessage("Last step undone", 8000)  # 8000 ms = 8 seconds

    def redo(self):
        """Go forward again by one undone step."""
        if len(self.redo_list) == 0:  # nothing to redo
            return
        self.history.append(self.get_state())  # photograph of "now", so Undo can come back here
        next_state = self.redo_list.pop()
        self.restore_state(next_state)
        self.statusBar().showMessage("Step done again", 8000)

    def reset_processing(self):
        """Go back to the signal as it was just after loading."""
        self.history.clear()  # nothing to undo
        self.redo_list.clear()  # ... or to redo
        self.restore_state(self.loaded_state)

    def build_menu_bar(self):
        """Create the menus File, Process and Help."""
        # menuBar() already exists in every QMainWindow; "&File" means that Alt+F opens the menu
        file_menu = self.menuBar().addMenu("&File")
        # self. keeps the action, so the tool bar can use it too
        self.load_action = self.make_action("Load data...", self.load_data_button, "Ctrl+O")
        file_menu.addAction(self.load_action)
        self.recent_menu = file_menu.addMenu("Open recent")  # a menu inside a menu
        self.update_recent_menu()
        file_menu.addAction(self.make_action("Restart", self.restart_button))
        file_menu.addSeparator()  # a thin line between groups of items
        file_menu.addAction(self.make_action("Export data as txt...", self.export_as_txt_button))
        file_menu.addAction(self.make_action("Export data as csv...", self.export_as_csv_button))
        file_menu.addAction(self.make_action("Export data as Excel...", self.export_excel_button))
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)  # close() is a ready-made Qt function
        file_menu.addAction(quit_action)

        # The ampersand makes P a keyboard shortcut (Alt + P) for the menu
        process_menu = self.menuBar().addMenu("&Process")

        # first create the actions and keep them in variables ...
        self.normalise_action = self.make_action("Normalise to zero", self.normalise_button)
        self.baseline_action = self.make_action("Remove background", self.baseline_button)
        self.extrema_action = self.make_action("Apply beats", self.extrema_button)
        self.calibrate_action = self.make_action("Calibrate...", self.calibrate_button)
        self.savgol_action = self.make_action("Savitzky–Golay filter", self.savgol_button)
        self.undo_action = self.make_action("Undo", self.undo_button, "Ctrl+Z")
        self.redo_action = self.make_action("Redo", self.redo_button, "Ctrl+Y")
        self.reset_action = self.make_action("Reset processing", self.reset_button)
        self.analyse_action = self.make_action("Analyse data", self.analyse_data_button)

        # ... then put them into the menu
        process_menu.addAction(self.normalise_action)
        process_menu.addAction(self.baseline_action)
        process_menu.addAction(self.extrema_action)
        process_menu.addAction(self.calibrate_action)
        process_menu.addAction(self.savgol_action)
        process_menu.addSeparator()
        process_menu.addAction(self.undo_action)
        process_menu.addAction(self.redo_action)
        process_menu.addAction(self.reset_action)
        process_menu.addSeparator()
        process_menu.addAction(self.analyse_action)

        # The ampersand makes H a keyboard shortcut (Alt + H) for the menu
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(self.make_action("Data format", self.data_format_button))
        # Create an "About" menu action, connect it to the show_about method, and add it to the Help menu
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def set_icon(self, action, icon_name, color, tip):
        """Give an action its icon and the text that appears when the mouse stops over it."""
        if icon_name.endswith(".svg"):  # our own icon: it has its colours inside
            icon = QIcon(os.path.join(ICONS_FOLDER, icon_name))
        else:  # an icon from QtAwesome; color_disabled: its colour when the action is grey
            icon = qta.icon(icon_name, color=color, color_disabled="#c0c0c0")
        action.setIcon(icon)
        shortcut = action.shortcut().toString()  # for example "Ctrl+Z", or "" when there is none
        if shortcut:
            tip = f"{tip} ({shortcut})"
        action.setToolTip(tip)

    def set_icons(self):
        """Choose the icon, its colour and its description for every action of the tool bar."""
        blue = "#1f6fb2"
        gray = "#444444"
        green = "#2e8b57"
        self.set_icon(self.load_action, "mdi6.folder-open", blue, "Load data: open a recording")
        self.set_icon(self.normalise_action, "normalise.svg", None,
                      "Normalise to zero: move the signal down, so its lowest point is 0")
        self.set_icon(self.baseline_action, "background.svg", None,
                      "Remove background: subtract the dashed line from the signal")
        self.set_icon(self.extrema_action, "extrema.svg", None,
                      "Apply beats: keep the beats shown in the preview")
        self.set_icon(self.calibrate_action, "calibrate.svg", None,
                      "Calibrate: turn deflection [nm] into force [nN]")
        self.set_icon(self.savgol_action, "smooth.svg", None,
                      "Savitzky–Golay filter: make the signal smoother")
        self.set_icon(self.undo_action, "mdi6.undo", gray, "Undo the last step")
        self.set_icon(self.redo_action, "mdi6.redo", gray, "Redo the undone step")
        self.set_icon(self.reset_action, "mdi6.restore", gray,
                      "Reset processing: go back to the signal as it was after loading")
        self.set_icon(self.analyse_action, "mdi6.chart-box", green,
                      "Analyse data: open the window with the results")

    def build_action_bar(self):
        """Create the tool bar under the menus. It uses the same actions as the menus."""
        action_bar = self.addToolBar("Actions")  # addToolBar() exists in every QMainWindow
        action_bar.setMovable(False)  # the user can't drag it to another place
        action_bar.setIconSize(QSize(32, 32))  # width and height of the icons in pixels
        self.set_icons()

        action_bar.addAction(self.load_action)
        action_bar.addSeparator()  # a thin vertical line
        action_bar.addAction(self.normalise_action)
        action_bar.addAction(self.baseline_action)
        action_bar.addAction(self.extrema_action)
        action_bar.addAction(self.calibrate_action)
        action_bar.addAction(self.savgol_action)
        action_bar.addSeparator()
        action_bar.addAction(self.undo_action)
        action_bar.addAction(self.redo_action)
        action_bar.addAction(self.reset_action)
        action_bar.addSeparator()
        action_bar.addAction(self.analyse_action)

    def update_actions(self):
        """Give every menu item the same state (active or grey) as its button."""
        for action, button in self.linked_actions:
            action.setEnabled(button.isEnabled())
        self.recent_menu.setEnabled(self.load_data_button.isEnabled() and not self.recent_menu.isEmpty())

    def show_about(self):
        """Show who made the program and what it is for."""
        message = (
            "CardioMyoLyser\n\n"
            "Analysis of cardiomyocyte contractions recorded with an atomic force microscope (AFM).\n\n"
            "Author: Ihor Mokrytskyi\n"
            "Supervisor: dr Michał Sarna\n"
            "Jagiellonian University, Kraków"
        )
        QMessageBox.about(self, "About CardioMyoLyser", message)

    def dragEnterEvent(self, event):
        """Qt calls this when something is dragged over the window: accept it only if it is a file."""
        if event.mimeData().hasUrls():  # a dragged file comes as an address (URL)
            event.acceptProposedAction()

    def dropEvent(self, event):
        """Qt calls this when the file is dropped: open it."""
        file_path = event.mimeData().urls()[0].toLocalFile()  # [0]: if there are more files, take the first
        # open it a moment later, when the drop is finished; an error window would freeze the file manager
        QTimer.singleShot(0, lambda: self.open_file(file_path))

    def get_recent_files(self):
        """Return the list of the last opened files, the newest first."""
        # [] is the answer when nothing was saved yet; type=list: we always get a list
        return self.settings.value("recent_files", [], type=list)

    def add_recent_file(self, file_path):
        """Put a file at the top of the list of recent files."""
        file_path = os.path.abspath(file_path)  # the full path, with all folders
        files = self.get_recent_files()
        if file_path in files:  # already in the list: take it out, so it isn't there twice
            files.remove(file_path)
        files.insert(0, file_path)  # 0 = the first place
        self.settings.setValue("recent_files", files[:8])  # keep only the first 8
        self.update_recent_menu()

    def update_recent_menu(self):
        """Fill the menu "Open recent" again."""
        self.recent_menu.clear()
        for file_path in self.get_recent_files():
            if not os.path.exists(file_path):  # the file was deleted or moved: leave it out
                continue
            action = QAction(os.path.basename(file_path), self.recent_menu)
            action.setStatusTip(file_path)  # the full path appears in the status bar
            # path=file_path saves the path of THIS file; without it, every item would open the last one
            action.triggered.connect(lambda checked, path=file_path: self.open_file(path))
            self.recent_menu.addAction(action)
