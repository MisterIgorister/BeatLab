"""Small dialogs used by more than one window."""
from PyQt5.QtWidgets import QErrorMessage


def show_error(text, parent=None):
    """Show a modal error dialog with `text`.
    """
    error_dialog = QErrorMessage(parent)
    error_dialog.showMessage(text)
    error_dialog.setWindowTitle("Error")
    error_dialog.exec_()
