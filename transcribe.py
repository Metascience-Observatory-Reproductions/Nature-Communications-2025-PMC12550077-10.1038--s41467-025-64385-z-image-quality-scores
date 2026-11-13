"""Transcribe the two Table 3 sheets of the paper's Source Data workbook to CSV.

Optional: the CSVs are already in the repository. Needs openpyxl and the workbook, which is kept
(not committed) at sources/41467_2025_64385_MOESM4_ESM.xlsx.

Every cell is written with repr(float), so the CSV holds the stored double exactly.
"""
import csv
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
wb = openpyxl.load_workbook(HERE / "sources" / "41467_2025_64385_MOESM4_ESM.xlsx", data_only=True)
for sheet, out in (("Table 3_Brisque", "table3_brisque.csv"), ("Table 3_PIQE", "table3_piqe.csv")):
    ws = wb[sheet]
    rows = list(ws.iter_rows(min_row=3, max_row=304, values_only=True))   # header, 300 samples, Average
    with open(HERE / out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([repr(v) if isinstance(v, float) else v for v in r])
    print(sheet, "->", out, len(rows) - 1, "data rows")
