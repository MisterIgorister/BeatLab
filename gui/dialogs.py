"""Small dialogs used by more than one window."""
import os

from PyQt5.QtWidgets import QErrorMessage, QFileDialog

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