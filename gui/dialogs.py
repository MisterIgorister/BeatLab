"""Small dialogs used by more than one window."""
import os

from PyQt5.QtWidgets import QErrorMessage, QFileDialog, QMessageBox

def show_error(text, parent=None):
    """Show a modal error dialog with `text`.
    """
    error_dialog = QErrorMessage(parent)
    error_dialog.showMessage(text)
    error_dialog.setWindowTitle("Error")
    error_dialog.exec_()

def ask_excel_path(parent, recording_name, ending):
    """Ask where to save an Excel file; returns the path, or "" when nothing should be saved."""
    # splitext cuts off the extension: "Ms.407.txt" -> ("Ms.407", ".txt"); [0] = the first part
    suggested_name = os.path.splitext(recording_name)[0] + ending + ".xlsx"
    file_path, _ = QFileDialog.getSaveFileName(parent, "Save file", suggested_name, "Excel Files (*.xlsx)")
    if file_path and not file_path.lower().endswith(".xlsx"):
        show_error("The file name must end with .xlsx", parent)
        return ""
    return file_path


def ask_mode(parent):
    """Ask what the signal of a raw recording is; returns "Deflection", "Force" or "" (Cancel)."""
    box = QMessageBox(parent)
    box.setWindowTitle("Choose the mode")
    box.setText("What does the signal in this file show?")
    # our own buttons; we keep them in variables, so we can check later which one was clicked
    # every system sorts buttons by their role; with the same role they stay in our order
    deflection_button = box.addButton("Deflection [nm]", QMessageBox.ActionRole)
    force_button = box.addButton("Force [nN]", QMessageBox.ActionRole)
    cancel_button = box.addButton("Cancel", QMessageBox.ActionRole)
    box.setDefaultButton(deflection_button)  # the Enter key clicks this button
    box.setEscapeButton(cancel_button)  # the Esc key and the X of the window mean Cancel
    box.exec_()  # the program waits here until a button is clicked

    if box.clickedButton() == deflection_button:
        return "Deflection"
    if box.clickedButton() == force_button:
        return "Force"
    return ""
