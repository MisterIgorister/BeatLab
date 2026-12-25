"""MainWindow: load a recording, choose its mode, process it step by step and open the analysis.

The window only asks the user for values and shows results; the calculations are in core/, the file writing in
export/.
"""
import os

import numpy as np
import qtawesome as qta
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (QAction, QDockWidget, QDoubleSpinBox, QFileDialog, QInputDialog, QLabel,
                             QMainWindow, QMessageBox, QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget,
                             QGroupBox, QListWidget, QScrollArea)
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

# how close to a peak the user must click, in pixels on the screen (about the size of a marker);
# it only helps to hit the peak and changes no results
CLICK_DISTANCE = 15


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
        # the settings used for the applied beats: (prominence, k, rest window, glitches), or None
        self.beat_settings = None
        # the peaks that the user left out: their positions in y_data
        self.glitches = []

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
        # ---- settings
        self.order_spin = QSpinBox(self)
        self.order_spin.setRange(0, 20)  # the smallest and the largest order
        self.order_spin.setValue(2)  # the order at the start
        # change the number with the arrows or the mouse wheel, not by typing;
        # a box for typing would keep Ctrl+Z for its own text, and our Undo would not work
        self.order_spin.lineEdit().setReadOnly(True)
        self.prominence_spin = QDoubleSpinBox(self)
        self.prominence_spin.setDecimals(3)  # three digits after the decimal point
        self.prominence_spin.setRange(0, 1000000)
        self.prominence_spin.setValue(0)  # 0 = not chosen yet: the user types a value or clicks Suggest
        self.prominence_spin.setSingleStep(0.1)  # one click on the arrow: 3.0 -> 3.1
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

        self.init_ui()

    def init_ui(self):
        """Plot in the middle, Settings on the right, log at the bottom, menus and tool bar at the top."""
        self.setGeometry(300, 150, 1300, 750)  # x, y, width, height on the screen
        self.setWindowTitle("CardioMyoLyser")
        self.setAcceptDrops(True)  # files can be dragged into the window
        self.setStyleSheet("font-family: Arial; font-size: 18px;")

        plot_column = QVBoxLayout()
        plot_column.addWidget(self.toolbar)
        plot_column.addWidget(self.canvas)

        central_widget = QWidget()
        central_widget.setLayout(plot_column)
        self.setCentralWidget(central_widget)

        self.build_settings_panel()
        self.build_log_panel()
        self.build_menu_bar()
        self.build_action_bar()  # after the menus, because it uses their actions

        self.update_step_buttons()  # after the menus: before a file is loaded, most actions are grey

        self.canvas.draw_template()

        # signal -> slot: when something happens in Settings, the method is called
        # "clicked" comes only from the user; setChecked() in our code doesn't send it
        self.radio_d.clicked.connect(self.change_mode)
        self.radio_f.clicked.connect(self.change_mode)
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
        # Matplotlib calls plot_clicked when the user clicks on the plot
        self.canvas.mpl_connect("button_press_event", self.plot_clicked)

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
        scroll = QScrollArea()  # on a small screen the panel can be scrolled
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)  # the panel follows the width of the scroll area
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # scroll only up and down
        # as wide as the panel needs, plus some space for the scroll bar
        scroll.setMinimumWidth(panel.sizeHint().width() + 25)
        dock.setWidget(scroll)  # put our panel inside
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

    def make_action(self, text, method, shortcut=None):
        """Create an item for the menus and the tool bar; choosing it calls the given method."""
        action = QAction(text, self)
        # no brackets after method: we pass the method itself, Qt calls it later
        action.triggered.connect(method)
        # only some actions have a shortcut, for example "Ctrl+O"
        if shortcut is not None:
            action.setShortcut(shortcut)
        return action

    def update_step_buttons(self):
        """Make every action active or grey; it has the same state in the menu and in the tool bar."""
        # next_step is None only when no file is loaded
        file_open = self.next_step is not None

        # file: a new recording can be loaded only when none is open; exporting is the opposite
        self.load_action.setEnabled(not file_open)
        self.recent_menu.setEnabled(not file_open and not self.recent_menu.isEmpty())
        # with no recording open, there is nothing to close
        self.restart_action.setEnabled(file_open)
        self.export_txt_action.setEnabled(file_open)
        self.export_csv_action.setEnabled(file_open)
        self.export_excel_action.setEnabled(file_open)

        # processing: only the next step is active
        self.normalise_action.setEnabled(self.next_step == NORMALISE)
        self.baseline_action.setEnabled(self.next_step == BASELINE)
        self.extrema_action.setEnabled(self.can_apply_beats())
        self.update_glitch_action()
        # new beats in the preview must be applied first, otherwise the results would use the old ones
        self.calibrate_action.setEnabled(self.next_step == CALIBRATE and self.beats_are_current())
        self.savgol_action.setEnabled(self.can_filter())
        self.analyse_action.setEnabled(self.next_step == ANALYSE and self.beats_are_current())

        self.undo_action.setEnabled(len(self.history) > 0)
        self.redo_action.setEnabled(len(self.redo_list) > 0)
        self.reset_action.setEnabled(file_open)

        # settings
        self.suggest_button.setEnabled(self.beat_step_reached())
        # the mode can be changed only when a recording is open and no step was done yet
        mode_can_change = file_open and len(self.done_steps) == 0
        self.radio_d.setEnabled(mode_can_change)
        self.radio_f.setEnabled(mode_can_change)

    def can_filter(self):
        """True when the filter can be used: only once, and only before the beats are applied."""
        if self.next_step is None or self.beats is not None:  # no recording, or the beats are already applied
            return False
        step_names = [name for name, values in self.done_steps]
        return "Savitzky-Golay filter" not in step_names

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
            # isin: True for every peak that is in the list of glitches; ~ means "not"
            shown = ~np.isin(self.beats.peaks, self.glitches)  # a new glitch gets only its red cross
            self.plot_points(self.beats.onsets[shown], "^", "orange", "Onsets", filled=True)
            self.plot_points(self.beats.peaks[shown], "o", "green", "Peaks", filled=True)
            # beats that were cut off have no real end; & means "and"
            self.plot_points(self.beats.ends[shown & ~self.beats.cut_off], "v", "purple", "Ends", filled=True)

        if len(self.glitches) > 0:  # the peaks that the user clicked away
            self.plot_points(self.glitches, "x", "red", "Glitches", filled=True)

        # the preview: empty markers, only when the boxes show other values than the applied ones
        preview = self.get_preview()
        if preview is not None:
            peaks, beats, message = preview  # take the three items apart
            if len(peaks) > 0:
                self.plot_points(peaks, "o", "green", "Peaks (preview)", filled=False)
            if beats is not None:
                self.plot_points(beats.onsets, "^", "orange", "Onsets (preview)", filled=False)
                self.plot_points(beats.ends[~beats.cut_off], "v", "purple", "Ends (preview)", filled=False)
                message += ". Press Apply beats to keep them."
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
            self.show_error("A recording is already open. Choose Restart in the File menu first.")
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
            gaps = np.array(info["gaps"], dtype=bool)  # 1 becomes True, 0 becomes False
            if len(gaps) == 0:  # an older file without gaps: all are False
                gaps = np.zeros(len(onsets), dtype=bool)
            cut_off = np.array(info["cut off"], dtype=bool)
            cut_start = np.array(info["cut start"], dtype=bool)
            if len(cut_start) == 0:
                cut_start = np.zeros(len(onsets), dtype=bool)
            if len(cut_off) == 0:  # an older file without this line: all are False
                cut_off = np.zeros(len(onsets), dtype=bool)
            self.beats = Beats(onsets=onsets,
                               peaks=np.array(info["peaks"], dtype=int),
                               ends=np.array(info["ends"], dtype=int),
                               levels=levels,
                               follows_gap=gaps,
                               cut_off=cut_off,
                               cut_start=cut_start)
            # the boxes show the values these beats were found with; this happens before next_step is set,
            # so the boxes don't draw a preview yet
            self.set_beat_boxes()
            self.glitches = info["glitches"]
            self.beat_settings = self.get_beat_settings()
        self.next_step = info["next step"]

        # the names: an exported file remembers the name of the original recording
        opened_name = os.path.basename(file_path)  # only the name, without the folders
        self.file_name = info["file"] or opened_name  # "or": if the first one is empty, take the second
        self.info_label.setText(f"{opened_name}  |  {len(self.x_data)} points")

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
        """The three beat boxes and the glitches as one tuple: (prominence, k, rest window, glitches)."""
        # tuple(): an unchangeable copy of the list
        return (self.prominence_spin.value(), self.k_spin.value(), self.rest_spin.value(),
                tuple(self.glitches))

    def set_beat_boxes(self):
        """Put the values of the last "Find beats" step into the three boxes (used after opening a file)."""
        for name, values in reversed(self.done_steps):  # reversed: start from the last step
            if name == "Find beats":
                self.prominence_spin.setValue(values["prominence"])
                self.k_spin.setValue(values["k"])
                self.rest_spin.setValue(values["rest window"])
                return

    def get_preview(self):
        """The estimated beats for the values in the boxes: (peaks, beats, message), or None."""
        if not self.beat_step_reached():  # too early
            return None
        settings = self.get_beat_settings()
        if self.beats is not None and settings == self.beat_settings:  # already applied
            return None
        prominence, k, rest_time, glitches = settings  # take the tuple apart
        if prominence == 0:  # not chosen yet: no peaks, no beats, only a message
            return np.array([], dtype=int), None, "Set the prominence or click Suggest."
        return detection.estimate_beats(self.x_data, self.y_data, prominence, k, rest_time, glitches)

    def beat_settings_changed(self):
        """A value in one of the beat boxes has changed: draw the new preview."""
        if not self.beat_step_reached():
            return
        if self.get_preview() is None:  # the boxes are back at the applied values
            self.statusBar().clearMessage()  # the old "Preview: ..." text would be wrong now
        self.plot_data()
        self.update_step_buttons()

    def can_mark_glitches(self):
        """True when beats were found (applied or in the preview) and the signal is not calibrated yet."""
        # after calibration the signal is in nN, but the prominence in the box is still in nm
        if not self.beat_step_reached() or "Calibrate" in [name for name, values in self.done_steps]:
            return False
        # glitches: if the user marked all the peaks, he must be able to bring them back
        return self.beats is not None or self.can_apply_beats() or len(self.glitches) > 0

    def update_glitch_action(self):
        """Make "Mark glitches" active or gray; when it goes gray, it is switched off too."""
        can_mark = self.can_mark_glitches()
        self.glitch_action.setEnabled(can_mark)
        if not can_mark:
            self.glitch_action.setChecked(False)

    def mark_glitches(self, checked):
        """The user switched "Mark glitches" on or off; the marking itself happens in plot_clicked()."""
        if checked:
            self.statusBar().showMessage("Click on a beat to leave it out, click on a red cross to include it again.")
        else:
            self.statusBar().clearMessage()

    def plot_clicked(self, event):
        """A click on a beat leaves it out (red cross); a click on a red cross includes it again."""
        if not self.glitch_action.isChecked():  # "Mark glitches" is switched off
            return
        # zoom or pan is on, it is not the left button (1), or the click is outside the plot
        if self.toolbar.mode or event.button != 1 or event.inaxes != self.canvas.axis:
            return

        # everything that can be clicked: the peaks and the glitches
        peaks = detection.find_beat_peaks(self.y_data, self.prominence_spin.value())
        points = np.union1d(peaks, self.glitches).astype(int)
        if len(points) == 0:
            return
        # transData turns times and heights into pixels, so we can compare them with the mouse
        pixels = self.canvas.axis.transData.transform(
            np.column_stack([self.x_data[points], self.y_data[points]]))
        # hypot: the straight distance (Pythagoras) from the mouse to every point
        distances = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
        nearest = np.argmin(distances)  # the position of the smallest distance
        if distances[nearest] > CLICK_DISTANCE:  # the click was not on a peak
            return

        before = self.get_state()  # photograph BEFORE the click changes anything
        index = int(points[nearest])
        # only the clicked peak changes; what happens to the peaks next to it is up to the user
        if index in self.glitches:  # a red cross: it is a normal peak again
            self.glitches.remove(index)
        else:  # a beat: leave it out
            self.glitches.append(index)
            self.glitches.sort()

        self.setFocus()  # the cursor leaves the number box, so Ctrl+Z works for our Undo
        # drawing again would lose the zoom, so remember what is visible and put it back
        x_limits, y_limits = self.canvas.axis.get_xlim(), self.canvas.axis.get_ylim()
        self.beat_settings_changed()  # shows the new preview
        if self.beats is not None and self.can_apply_beats():
            self.apply_beats()  # the beats were applied before: use the new glitches at once
            self.history[-1] = before  # Undo goes back to the moment before this click
        self.canvas.axis.set_xlim(x_limits)
        self.canvas.axis.set_ylim(y_limits)
        self.canvas.draw()

    def apply_beats(self):
        """Keep the beats of the preview; they replace the beats applied before (if there were any)."""
        self.setFocus()  # the cursor leaves the number box, so Ctrl+Z works for our Undo
        if not self.can_apply_beats():  # nothing new to apply
            return
        before = self.get_state()  # photograph BEFORE the step changes anything
        prominence, k, rest_time, glitches = self.get_beat_settings()
        self.beats = self.get_preview()[1]  # the beats of the preview
        self.beat_settings = (prominence, k, rest_time, glitches)

        self.save_state(before)  # the step is finished, so keep the photograph
        # the beats were changed again right away: the new line in the log replaces the old one
        if self.done_steps[-1][0] == "Find beats":  # [-1] = the last step, [0] = its name
            self.done_steps.pop()
        self.add_step("Find beats", {"prominence": prominence, "k": k, "rest window": rest_time,
                                     "glitches": len(glitches)})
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
        if self.beats is None:
            return True
        # new are other beats, or other glitches (item 3 of the settings)
        return not beats.same_as(self.beats) or tuple(self.glitches) != self.beat_settings[3]

    def beats_are_current(self):
        """True when the applied beats fit what the plot shows, so they can be calibrated and analysed."""
        preview = self.get_preview()
        if preview is None:  # no preview: the plot shows the applied beats
            return True
        # the preview has no beats at all (for example, all peaks are left out), or it has other beats
        return preview[1] is not None and not self.can_apply_beats()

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

        self.glitches = []  # the filter moves the peaks a little, so the old positions are wrong
        self.plot_data()
        self.save_state(before)  # the step is finished, so keep the photograph
        self.add_step("Savitzky-Golay filter", {"window length": window_length, "polynomial order": poly_order})
        self.update_step_buttons()  # makes Undo active and the filter grey
        self.show_baseline_preview()  # the signal has changed, so its background has too

    def analyse_data(self):
        """Open the analysis window for the current signal and beats."""
        self.analyse_action.setDisabled(True)  # grey as long as the analysis window is open
        self.analysis_window = AnalysisWindow(
            x_data=self.x_data,
            y_data=self.y_data,
            beats=self.beats,
            unit=unit_of(self.radio_f.isChecked()),
            file_name=self.file_name,
            steps_rows=self.get_steps_rows(),
            glitch_times=self.x_data[list(self.beat_settings[3])],  # item 3 of the settings: the glitches
        )
        self.analysis_window.show()
        # when the analysis window closes, "Analyse data" can be chosen again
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
        # the glitches of the APPLIED beats: item 3 of the settings (counting starts at 0)
        glitches = self.beat_settings[3] if self.beat_settings is not None else ()
        return steps.info_lines(self.file_name, mode, self.next_step, self.done_steps, self.beats, glitches)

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
        """Go back to the starting state: no data, only "Load data" available."""
        self.x_data = np.array([])
        self.y_data = np.array([])
        self.beats = None
        self.beat_settings = None
        self.glitches = []  # they belong to the closed recording
        self.loaded_state = None  # forget the original signal too
        self.history.clear()  # no recording: nothing left to undo
        self.redo_list.clear()  # ... or to redo
        self.next_step = None
        self.prominence_spin.setValue(0)  # the next recording needs its own prominence
        self.done_steps.clear()  # no recording: no finished steps
        self.update_log()
        self.file_name = ""
        self.info_label.setText("No recording loaded")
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
            "glitches": self.glitches.copy(),
            "next_step": self.next_step,
            "force_mode": self.radio_f.isChecked(),  # True = Force, False = Deflection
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
        self.glitches = state["glitches"].copy()
        self.next_step = state["next_step"]
        self.done_steps = state["done_steps"].copy()  # a copy, so new steps don't change the photograph
        self.update_log()

        # the mode (selecting one radio button unselects the other)
        if state["force_mode"]:
            self.radio_f.setChecked(True)
        else:
            self.radio_d.setChecked(True)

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
        self.load_action = self.make_action("Load data...", self.load_data, "Ctrl+O")
        file_menu.addAction(self.load_action)
        self.recent_menu = file_menu.addMenu("Open recent")  # a menu inside a menu
        self.update_recent_menu()
        # self. keeps the action, so the tool bar can use it too
        self.restart_action = self.make_action("Restart", self.restart)
        file_menu.addAction(self.restart_action)
        file_menu.addSeparator()  # a thin line between groups of items
        # lambda: a small function without a name; it keeps "txt" ready until the item is chosen
        self.export_txt_action = self.make_action("Export data as txt...", lambda: self.export_data("txt"))
        self.export_csv_action = self.make_action("Export data as csv...", lambda: self.export_data("csv"))
        self.export_excel_action = self.make_action("Export data as Excel...", self.export_excel)
        file_menu.addAction(self.export_txt_action)
        file_menu.addAction(self.export_csv_action)
        file_menu.addAction(self.export_excel_action)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)  # close() is a ready-made Qt function
        file_menu.addAction(quit_action)

        # The ampersand makes P a keyboard shortcut (Alt + P) for the menu
        process_menu = self.menuBar().addMenu("&Process")

        # first create the actions and keep them in variables ...
        self.normalise_action = self.make_action("Normalise to zero", self.normalise_to_zero)
        self.baseline_action = self.make_action("Remove background", self.remove_background)
        self.extrema_action = self.make_action("Apply beats", self.apply_beats)
        self.glitch_action = self.make_action("Mark glitches", self.mark_glitches)
        self.glitch_action.setCheckable(True)  # a switch: it stays on until it is clicked again
        self.calibrate_action = self.make_action("Calibrate...", self.calibrate)
        self.savgol_action = self.make_action("Savitzky–Golay filter", self.apply_savgol)
        self.undo_action = self.make_action("Undo", self.undo, "Ctrl+Z")
        self.redo_action = self.make_action("Redo", self.redo, "Ctrl+Y")
        self.reset_action = self.make_action("Reset processing", self.reset_processing)
        self.analyse_action = self.make_action("Analyse data", self.analyse_data)

        # ... then put them into the menu
        process_menu.addAction(self.normalise_action)
        process_menu.addAction(self.baseline_action)
        process_menu.addAction(self.extrema_action)
        process_menu.addAction(self.glitch_action)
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
        help_menu.addAction(self.make_action("Data format", self.show_data_format))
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
        self.set_icon(self.restart_action, "mdi6.restore", gray,
                      "Restart: close this recording, so you can load another one")
        self.set_icon(self.normalise_action, "normalise.svg", None,
                      "Normalise to zero: move the signal down, so its lowest point is 0")
        self.set_icon(self.baseline_action, "background.svg", None,
                      "Remove background: subtract the dashed line from the signal")
        self.set_icon(self.extrema_action, "extrema.svg", None,
                      "Apply beats: keep the beats shown in the preview")
        self.set_icon(self.glitch_action, "glitch.svg", None,
                      "Mark glitches: switch it on, then click on a peak to leave it out or to include it again")
        self.set_icon(self.calibrate_action, "calibrate.svg", None,
                      "Calibrate: turn deflection [nm] into force [nN]")
        self.set_icon(self.savgol_action, "smooth.svg", None,
                      "Savitzky–Golay filter: make the signal smoother")
        self.set_icon(self.undo_action, "mdi6.undo", gray, "Undo the last step")
        self.set_icon(self.redo_action, "mdi6.redo", gray, "Redo the undone step")
        self.set_icon(self.reset_action, "mdi6.skip-backward-outline", gray,
                      "Reset processing: go back to the signal as it was after loading")
        self.set_icon(self.analyse_action, "mdi6.chart-box", green,
                      "Analyse data: open the window with the results")
        self.set_icon(self.export_txt_action, "mdi6.file-document-outline", blue,
                      "Export data as txt: save the signal as a text file")
        self.set_icon(self.export_csv_action, "mdi6.file-delimited-outline", blue,
                      "Export data as csv: save the signal as a csv file")
        self.set_icon(self.export_excel_action, "mdi6.file-excel-outline", green,
                      "Export data as Excel: save the signal as an Excel file")

    def build_action_bar(self):
        """Create the tool bar under the menus. It uses the same actions as the menus."""
        action_bar = self.addToolBar("Actions")  # addToolBar() exists in every QMainWindow
        action_bar.setMovable(False)  # the user can't drag it to another place
        action_bar.setIconSize(QSize(32, 32))  # width and height of the icons in pixels
        self.set_icons()

        action_bar.addAction(self.load_action)
        action_bar.addAction(self.restart_action)  # next to Load data: both are about the whole file
        action_bar.addSeparator()  # a thin vertical line
        action_bar.addAction(self.normalise_action)
        action_bar.addAction(self.baseline_action)
        action_bar.addAction(self.extrema_action)
        action_bar.addAction(self.glitch_action)
        action_bar.addAction(self.calibrate_action)
        action_bar.addAction(self.savgol_action)
        action_bar.addSeparator()
        action_bar.addAction(self.undo_action)
        action_bar.addAction(self.redo_action)
        action_bar.addAction(self.reset_action)
        action_bar.addSeparator()
        action_bar.addAction(self.analyse_action)
        action_bar.addSeparator()
        action_bar.addAction(self.export_txt_action)
        action_bar.addAction(self.export_csv_action)
        action_bar.addAction(self.export_excel_action)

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
