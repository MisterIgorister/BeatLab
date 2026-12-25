"""The program as the user sees it: buttons, clicks on the plot, undo, exported files and the analysis window."""
import numpy as np
import openpyxl
import pytest
from PyQt5.QtCore import QPoint, QSettings, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

application = QApplication.instance() or QApplication(["tests"])

import gui.analysis_window as analysis_module
import gui.main_window as main_module
from conftest import smooth_beat
from core import metrics


@pytest.fixture
def program(tmp_path, monkeypatch):
    """A main window with a made-up recording: 9 beats and one early peak at 15.5 s, loaded as `mode`."""
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "settings"))
    errors = []
    monkeypatch.setattr(main_module, "show_error", lambda text, parent=None: errors.append(text))
    x = np.arange(0, 40, 0.02)
    y = 5 + sum(smooth_beat(x, s) for s in range(2, 38, 4)) + smooth_beat(x, 15.1, 20)
    y += np.random.default_rng(0).normal(0, 0.3, len(x))
    path = tmp_path / "recording.txt"
    np.savetxt(path, np.column_stack([x, y]), delimiter="\t", header="s\tnm", comments="")
    windows = []

    def start(mode="Force", steps=True, file=path):
        monkeypatch.setattr(main_module, "ask_mode", lambda parent: mode)
        window = main_module.MainWindow()
        window.errors = errors
        windows.append(window)
        window.show()
        window.open_file(str(file))
        if steps:
            window.normalise_action.trigger()
            window.baseline_action.trigger()
            window.prominence_spin.setValue(6)
            window.extrema_action.trigger()
        return window

    yield start
    for window in windows:
        window.deleteLater()


def click(window, time):
    """A real mouse click on the highest point near the given time."""
    near = np.flatnonzero(np.abs(window.x_data - time) < 0.3)
    index = near[np.argmax(window.y_data[near])]
    px, py = window.canvas.axis.transData.transform((window.x_data[index], window.y_data[index]))
    QTest.mouseClick(window.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(round(px), round(window.canvas.height() - py)))


def marked(window):
    return np.round(window.x_data[window.glitches], 1).tolist()


# ---- the order of the steps
def test_only_the_next_step_is_active(program):
    window = program(mode="Deflection", steps=False)
    actions = [window.normalise_action, window.baseline_action, window.extrema_action, window.calibrate_action,
               window.analyse_action]
    active = lambda: [action.isEnabled() for action in actions].index(True)
    assert active() == 0
    window.normalise_action.trigger()
    assert active() == 1 and window.y_data.min() == 0
    window.baseline_action.trigger()
    window.prominence_spin.setValue(6)
    assert active() == 2
    window.extrema_action.trigger()
    assert active() == 3


def test_force_recording_needs_no_calibration(program):
    window = program(mode="Force")
    assert window.analyse_action.isEnabled() and not window.calibrate_action.isEnabled()


def test_undo_and_redo_go_through_every_step(program):
    window = program()
    signals = [window.y_data.copy()]
    while window.undo_action.isEnabled():
        window.undo_action.trigger()
        signals.append(window.y_data.copy())
    assert len(signals) == 4 and window.beats is None and window.done_steps == []
    for signal in reversed(signals[:-1]):
        window.redo_action.trigger()
        assert np.array_equal(window.y_data, signal)
    assert len(window.beats) == 10


def test_restart_and_reset(program):
    window = program()
    raw = window.loaded_state["y_data"].copy()
    window.reset_action.trigger()
    assert np.array_equal(window.y_data, raw) and window.beats is None
    window.restart_action.trigger()
    assert len(window.y_data) == 0 and window.load_action.isEnabled() and not window.restart_action.isEnabled()


# ---- clicking
def test_click_leaves_out_and_brings_back_one_peak(program):
    window = program()
    click(window, 15.5)
    assert len(window.beats) == 10  # "Mark glitches" is off: nothing happens
    window.glitch_action.trigger()
    before = window.beats.peaks.tolist()
    click(window, 15.5)
    assert marked(window) == [15.5] and len(set(before) - set(window.beats.peaks.tolist())) == 1
    click(window, 15.5)
    assert marked(window) == [] and window.beats.peaks.tolist() == before


def test_undo_takes_back_one_click(program):
    window = program()
    window.glitch_action.trigger()
    click(window, 15.5)
    click(window, 22.4)
    window.undo_action.trigger()
    assert marked(window) == [15.5] and len(window.beats) == 9
    window.redo_action.trigger()
    assert marked(window) == [15.5, 22.4] and len(window.beats) == 8


def test_click_with_zoom_on_or_far_from_a_peak_does_nothing(program):
    window = program()
    window.glitch_action.trigger()
    window.toolbar.zoom()
    click(window, 15.5)
    window.toolbar.zoom()
    QTest.mouseClick(window.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(300, 200))
    assert marked(window) == []


def test_results_always_fit_the_plot_when_all_peaks_are_left_out(program):
    """All beats are clicked away: the old beats must not be analysed."""
    window = program()
    window.glitch_action.trigger()
    for time in window.x_data[window.beats.peaks].tolist():
        click(window, time)
    assert len(window.glitches) == 10
    assert window.beats is None or len(window.beats) == 0 or not window.analyse_action.isEnabled()


def test_changed_setting_must_be_applied_before_the_analysis(program):
    window = program()
    window.k_spin.setValue(6)
    assert window.extrema_action.isEnabled() and not window.analyse_action.isEnabled()
    window.extrema_action.trigger()
    assert window.analyse_action.isEnabled()


# ---- files
@pytest.mark.parametrize("ending", ["txt", "csv", "xlsx"])
def test_exported_file_opens_with_the_same_beats(program, tmp_path, monkeypatch, ending):
    window = program()
    window.glitch_action.trigger()
    click(window, 15.5)
    path = str(tmp_path / f"export.{ending}")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *args: (path, "")))
    monkeypatch.setattr(main_module, "ask_excel_path", lambda *args: path)
    window.export_excel() if ending == "xlsx" else window.export_data(ending)
    again = program(steps=False, file=path)
    assert again.errors == []
    assert again.beats.same_as(window.beats) and again.glitches == window.glitches
    assert again.y_data == pytest.approx(window.y_data) and again.done_steps == window.done_steps
    assert again.analyse_action.isEnabled()


@pytest.mark.parametrize("text, message", [("", "No data"), ("s nm\n0 1\n1 x\n2 3\n3 4\n", "Line 3"),
                                           ("0 1\n1 nan\n2 3\n3 4\n4 5\n", "Line 2")])
def test_bad_file_gives_a_message(program, tmp_path, text, message):
    path = tmp_path / "bad.txt"
    path.write_text(text)
    window = program(steps=False, file=path)
    assert len(window.errors) == 1 and message in window.errors[0]
    assert window.next_step is None


@pytest.mark.parametrize("text", ["0,5;1,5\n1,0;2,5\n1,5;3,5\n", "t,y\n0.5,1.5\n1.0,2.5\n1.5,3.5\n",
                                  "0.5\t1.5\n1.0\t2.5\n1.5\t3.5\n"])
def test_file_formats(tmp_path, text):
    path = tmp_path / "format.txt"
    path.write_text(text)
    x, y, lines = main_module.file_io.read_recording(str(path))
    assert (x, y, lines) == ([0.5, 1.0, 1.5], [1.5, 2.5, 3.5], [])


# ---- calibration and analysis
def test_calibration_multiplies_heights_and_keeps_times(program, monkeypatch):
    window = program(mode="Deflection")
    signal, beats = window.y_data.copy(), window.beats
    window.get_float_value = lambda *args, **kwargs: 0.05
    window.ask = lambda *args: QMessageBox.Ok
    window.calibrate_action.trigger()
    assert window.y_data == pytest.approx(signal * 0.05) and window.radio_f.isChecked()
    assert np.array_equal(window.beats.ends, beats.ends) and window.beats.levels == pytest.approx(beats.levels * 0.05)
    assert not window.glitch_action.isEnabled()
    window.undo_action.trigger()
    assert np.array_equal(window.y_data, signal) and window.radio_d.isChecked()


def test_cancelled_calibration_changes_nothing(program):
    window = program(mode="Deflection")
    signal = window.y_data.copy()
    window.get_float_value = lambda *args, **kwargs: 0.05
    window.ask = lambda *args: QMessageBox.Cancel
    window.calibrate_action.trigger()
    assert np.array_equal(window.y_data, signal) and window.radio_d.isChecked()


def test_analysis_window_shows_the_calculated_values(program):
    window = program()
    window.glitch_action.trigger()
    click(window, 15.5)
    window.analyse_action.trigger()
    analysis = window.analysis_window
    values = metrics.per_beat_metrics(window.x_data, window.y_data, window.beats)
    for row in range(9):
        for column in range(10):
            text = analysis.beats_table.item(row, column + 1).text()
            if np.isnan(values[row, column]):
                assert text == "–"
            else:
                assert float(text) == pytest.approx(values[row, column], abs=1e-5)
    assert "f = 0.25" in analysis.freq_label.text() and "1 (at 15.5 s)" in analysis.freq_label.text()
    assert "4 to 5" in analysis.interval_label.text() and analysis.intervals_table.rowCount() == 7
    # untick beat 1: the statistics and the intervals follow
    analysis.beats_table.item(0, 0).setCheckState(Qt.Unchecked)
    assert "8 of 9" in analysis.freq_label.text() and analysis.intervals_table.rowCount() == 6
    assert float(analysis.stats_table.item(2, 0).text()) == pytest.approx(values[1:, 0].mean(), abs=1e-5)


def test_excel_results_are_the_same_as_in_the_window(program, tmp_path, monkeypatch):
    window = program()
    window.analyse_action.trigger()
    analysis = window.analysis_window
    path = str(tmp_path / "results.xlsx")
    monkeypatch.setattr(analysis_module, "ask_excel_path", lambda *args: path)
    analysis.export_beats_excel()
    rows = list(openpyxl.load_workbook(path).worksheets[0].iter_rows(min_row=2, values_only=True))
    saved = np.array([row[1:] for row in rows], dtype=float)  # an empty cell (None) becomes NaN
    assert np.allclose(saved, analysis.per_contraction_data, equal_nan=True)
    analysis.export_stats_excel()
    rows = list(openpyxl.load_workbook(path).worksheets[0].iter_rows(min_row=2, max_row=6, values_only=True))
    assert np.allclose(np.array([row[1:] for row in rows], dtype=float), analysis.stats_data, equal_nan=True)


def test_filter_forgets_the_glitches_and_works_only_before_the_beats(program):
    window = program(steps=False)
    window.normalise_action.trigger()
    window.baseline_action.trigger()
    window.prominence_spin.setValue(6)
    window.glitch_action.trigger()
    click(window, 15.5)
    assert marked(window) == [15.5]
    window.savgol_action.trigger()
    assert marked(window) == [] and not window.savgol_action.isEnabled()
