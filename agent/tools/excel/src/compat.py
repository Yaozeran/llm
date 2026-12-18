"""
Convert workbook values between .xls and .xlsx.

Usage:
    python tools/excel/src/compat.py workbook.xls
    python tools/excel/src/compat.py workbook.xlsx --output converted.xls
"""


from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

from openpyxl import Workbook, load_workbook
import xlrd
import xlwt
from xlrd.biffh import XLRDError


def xls_to_xlsx(xls_path: Path, xlsx_path: Optional[Path] = None) -> Path:
    """
    Convert a .xls file to .xlsx using xlrd and openpyxl (data values only).
    """
    xls_path = Path(xls_path)
    xlsx_path = xls_path.with_suffix(".xlsx") if xlsx_path is None else Path(xlsx_path)

    xls_wb = xlrd.open_workbook(str(xls_path))
    xlsx_wb = Workbook()

    if xlsx_wb.active is not None:
        xlsx_wb.remove(xlsx_wb.active)

    for sheet_name in xls_wb.sheet_names():
        xls_ws = xls_wb.sheet_by_name(sheet_name)
        clean_name = sheet_name.strip()
        xlsx_ws = xlsx_wb.create_sheet(title=clean_name[:31])  # Excel 31-char limit

        for r in range(xls_ws.nrows):
            for c in range(xls_ws.ncols):
                cell_value = xls_ws.cell_value(r, c)
                cell_type = xls_ws.cell_type(r, c)

                if cell_type == xlrd.XL_CELL_EMPTY:
                    continue

                if cell_type == xlrd.XL_CELL_DATE:
                    if isinstance(cell_value, (int, float)):
                        date_tuple = xlrd.xldate_as_tuple(float(cell_value), xls_wb.datemode)
                        if date_tuple[3:] == (0, 0, 0):  # date only
                            cell_value = datetime(*date_tuple[:3])
                        else:
                            cell_value = datetime(*date_tuple)
                elif cell_type == xlrd.XL_CELL_BOOLEAN:
                    cell_value = bool(cell_value)
                elif cell_type == xlrd.XL_CELL_ERROR:
                    cell_value = None

                xlsx_ws.cell(row=r + 1, column=c + 1, value=cell_value)

    xlsx_wb.save(str(xlsx_path))
    return xlsx_path

def xlsx_to_xls(xlsx_path: Path, xls_path: Optional[Path] = None) -> Path:
    """
    Convert a .xlsx file to .xls using openpyxl and xlwt (data values only).
    """
    xlsx_path = Path(xlsx_path)
    xls_path = xlsx_path.with_suffix(".xls") if xls_path is None else Path(xls_path)

    xlsx_wb = load_workbook(str(xlsx_path), data_only=True)
    xls_wb = xlwt.Workbook()

    for sheet_name in xlsx_wb.sheetnames:
        xlsx_ws = xlsx_wb[sheet_name]
        xls_ws = xls_wb.add_sheet(sheet_name[:31])

        for r in range(1, xlsx_ws.max_row + 1):
            for c in range(1, xlsx_ws.max_column + 1):
                cell = xlsx_ws.cell(row=r, column=c)
                value = cell.value

                if value is None:
                    continue

                if isinstance(value, datetime):
                    date_fmt = xlwt.XFStyle()
                    date_fmt.num_format_str = "YYYY-MM-DD"
                    xls_ws.write(r - 1, c - 1, value, date_fmt)
                elif isinstance(value, bool):
                    xls_ws.write(r - 1, c - 1, value)
                elif isinstance(value, (int, float)):
                    xls_ws.write(r - 1, c - 1, value)
                else:
                    xls_ws.write(r - 1, c - 1, str(value))

    xls_wb.save(str(xls_path))
    return xls_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Source workbook")
    parser.add_argument("-o", "--output", type=Path, help="Output path (default: change the input extension)")
    args = parser.parse_args()

    source = args.input
    if source.suffix.lower() == ".xls":
        convert = xls_to_xlsx
        output_suffix = ".xlsx"
    elif source.suffix.lower() == ".xlsx":
        convert = xlsx_to_xls
        output_suffix = ".xls"
    else:
        parser.error("Input must have an .xls or .xlsx extension")

    output = args.output if args.output is not None else source.with_suffix(output_suffix)
    if output.suffix.lower() != output_suffix:
        parser.error(f"Output must have a {output_suffix} extension")
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")

    try:
        converted = convert(source, output)
    except (OSError, ValueError, BadZipFile, XLRDError) as error:
        parser.exit(1, f"compat: {error}\n")
    print(converted)


if __name__ == "__main__":
    main()
