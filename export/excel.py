"""Writing results to Excel files (.xlsx). No Qt: can be used and tested without any window."""
import math

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


def write_excel(file_path, sheets):
    """Write one Excel file; `sheets` is a list of pairs (sheet name, rows), the first row has the titles."""
    workbook = Workbook()
    workbook.remove(workbook.active)  # a new workbook has one empty sheet; we make our own

    for sheet_name, rows in sheets:
        sheet = workbook.create_sheet(sheet_name)
        for row in rows:
            # NaN means "no number" (for example the SD of one beat): leave that cell empty
            clean_row = [None if isinstance(value, float) and math.isnan(value) else value for value in row]
            sheet.append(clean_row)  # puts the row under the last one

        for cell in sheet[1]:  # sheet[1] = the first row; Excel counts from 1
            cell.font = Font(bold=True)
        sheet.freeze_panes = "A2"  # everything above A2 (the titles) stays visible when we scroll
        for number in range(1, sheet.max_column + 1):
            letter = get_column_letter(number)  # 1 -> "A", 2 -> "B"
            sheet.column_dimensions[letter].width = 22

    workbook.save(file_path)