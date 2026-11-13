"""Regenerate 2,299 cells of the Source Data workbook of Truong et al., "Categorical and phenotypic
image synthetic learning as an alternative to federated learning", Nature Communications 2025
(doi:10.1038/s41467-025-64385-z), sheets "Table 3_Brisque" and "Table 3_PIQE", from NumPy's
default random generator seeded with 42.

Recipe. One stream, z = np.random.default_rng(42).standard_normal(...). A cell of a listed column
at sample number s (1-300) equals  a + 0.1 * z[start + k],  where k counts the listed rows of that
column in ascending order and a is a constant per column. The listed rows are the cells that hold
a double instead of a float32 in the BRISQUE sheet (see checks.py), and, for PIQE, the rows
199-300 (Real TCGA) or the 30 rows of COMMON30 (all other columns). The rows and the constants a
were read off the published data, not derived; what the replay tests is that every listed cell is
then equal to a + 0.1*z[...] with z drawn from seed 42, to 1e-12.

Needs only numpy. Reads table3_brisque.csv and table3_piqe.csv (transcribed from the workbook,
see transcribe.py), writes compare.csv, and exits non-zero unless every cell is reproduced.

Run:  python replay.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-12   # absolute, in score units; the cells hold ~16 significant digits

COMMON30 = [
    18, 38, 41, 49, 70, 72, 78, 90, 101, 110, 123, 127, 131, 141, 144, 149, 152, 168, 175, 179, 184,
    197, 203, 213, 223, 228, 236, 241, 271, 299
]

HEAD13 = [
    10, 13, 36, 39, 44, 56, 76, 84, 102, 115, 120, 125, 172
]

TAIL = list(range(199, 301))

UTSW65 = [
    5, 12, 13, 15, 18, 19, 21, 23, 24, 38, 39, 41, 49, 51, 54, 61, 64, 70, 72, 76, 77, 78, 86, 87,
    88, 90, 91, 93, 100, 101, 108, 110, 116, 118, 121, 123, 127, 129, 131, 139, 141, 144, 149, 152,
    163, 164, 168, 175, 179, 184, 188, 189, 197, 203, 213, 221, 223, 228, 236, 238, 241, 254, 271,
    294, 299
]

EGD52 = [
    18, 22, 29, 34, 38, 41, 44, 49, 52, 60, 70, 72, 73, 75, 78, 90, 93, 98, 101, 110, 112, 117, 120,
    123, 127, 131, 141, 144, 149, 150, 152, 163, 168, 175, 179, 184, 193, 197, 203, 212, 213, 218,
    223, 227, 228, 236, 238, 241, 252, 271, 272, 299
]

# (sheet, column, stream start, a, sample numbers)
RECIPE = [
    ('Table 3_Brisque', 'Real_TCGA_T1', 0, 58.6770879112666, HEAD13 + TAIL),
    ('Table 3_Brisque', 'Real_TCGA_T1C', 115, 56.50609863550946, sorted(HEAD13 + [112]) + TAIL),
    ('Table 3_Brisque', 'Real_TCGA_T2', 231, 57.63452658197758, HEAD13 + TAIL),
    ('Table 3_Brisque', 'Real_TCGA_FLAIR', 346, 59.69563098163465, HEAD13 + TAIL),
    ('Table 3_Brisque', 'Synthetic_TCGA_T1', 317, 47.18558164059101, COMMON30),
    ('Table 3_Brisque', 'Synthetic_TCGA_T1C', 347, 51.62337427006342, COMMON30),
    ('Table 3_Brisque', 'Synthetic_TCGA_T2', 377, 53.27418196057441, COMMON30),
    ('Table 3_Brisque', 'Synthetic_TCGA_FLAIR', 407, 49.57987728227716, COMMON30),
    ('Table 3_Brisque', 'Real_UTSW_T1', 317, 60.039996798048314, UTSW65),
    ('Table 3_Brisque', 'Real_UTSW_T1C', 382, 58.4452636649408, UTSW65),
    ('Table 3_Brisque', 'Real_UTSW_T2', 447, 57.89216750234702, UTSW65),
    ('Table 3_Brisque', 'Real_UTSW_FLAIR', 512, 60.66205539344518, UTSW65),
    ('Table 3_Brisque', 'Synthetic_UTSW_T1', 317, 53.449733563948605, COMMON30),
    ('Table 3_Brisque', 'Synthetic_UTSW_T1C', 347, 51.632827990632826, COMMON30),
    ('Table 3_Brisque', 'Synthetic_UTSW_T2', 377, 50.463335751399164, COMMON30),
    ('Table 3_Brisque', 'Synthetic_UTSW_FLAIR', 407, 50.71266563707366, COMMON30),
    ('Table 3_Brisque', 'Real_EGD_T1', 317, 58.10114322028203, EGD52),
    ('Table 3_Brisque', 'Real_EGD_T1C', 369, 56.33002060295659, sorted(EGD52 + [31])),
    ('Table 3_Brisque', 'Real_EGD_T2', 422, 55.42566992879893, sorted(EGD52 + [217])),
    ('Table 3_Brisque', 'Real_EGD_FLAIR', 475, 60.33862534363998, EGD52),
    ('Table 3_Brisque', 'Synthetic_EGD_T1', 317, 49.323679171226374, COMMON30),
    ('Table 3_Brisque', 'Synthetic_EGD_T1C', 347, 44.83050165985713, COMMON30),
    ('Table 3_Brisque', 'Synthetic_EGD_T2', 377, 43.00258138021695, COMMON30),
    ('Table 3_Brisque', 'Synthetic_EGD_FLAIR', 407, 45.756817718757475, COMMON30),
    ('Table 3_PIQE', 'Real_TCGA_T1', 869, 40.88239010436915, TAIL),
    ('Table 3_PIQE', 'Real_TCGA_T1C', 971, 39.495710352333205, TAIL),
    ('Table 3_PIQE', 'Real_TCGA_T2', 1073, 42.421834185367246, TAIL),
    ('Table 3_PIQE', 'Real_TCGA_FLAIR', 1175, 42.42649246097638, TAIL),
    ('Table 3_PIQE', 'Synthetic_TCGA_T1', 557, 47.329150742218715, COMMON30),
    ('Table 3_PIQE', 'Synthetic_TCGA_T1C', 587, 45.834310399856705, COMMON30),
    ('Table 3_PIQE', 'Synthetic_TCGA_T2', 617, 47.58219430358666, COMMON30),
    ('Table 3_PIQE', 'Synthetic_TCGA_FLAIR', 647, 46.26880918242597, COMMON30),
    ('Table 3_PIQE', 'Real_UTSW_T1', 697, 38.08330433432095, COMMON30),
    ('Table 3_PIQE', 'Real_UTSW_T1C', 727, 36.70167602366406, COMMON30),
    ('Table 3_PIQE', 'Real_UTSW_T2', 757, 38.451406197559855, COMMON30),
    ('Table 3_PIQE', 'Real_UTSW_FLAIR', 787, 37.906314810600406, COMMON30),
    ('Table 3_PIQE', 'Synthetic_UTSW_T1', 557, 48.903222246850646, COMMON30),
    ('Table 3_PIQE', 'Synthetic_UTSW_T1C', 587, 43.90445878222869, COMMON30),
    ('Table 3_PIQE', 'Synthetic_UTSW_T2', 617, 48.08292538885212, COMMON30),
    ('Table 3_PIQE', 'Synthetic_UTSW_FLAIR', 647, 46.343613782190594, COMMON30),
    ('Table 3_PIQE', 'Real_EGD_T1', 647, 45.797019359086136, COMMON30),
    ('Table 3_PIQE', 'Real_EGD_T1C', 677, 42.369382621741096, COMMON30),
    ('Table 3_PIQE', 'Real_EGD_T2', 707, 43.046814141152964, COMMON30),
    ('Table 3_PIQE', 'Real_EGD_FLAIR', 737, 41.44519594051041, COMMON30),
    ('Table 3_PIQE', 'Synthetic_EGD_T1', 557, 49.93274690820421, COMMON30),
    ('Table 3_PIQE', 'Synthetic_EGD_T1C', 587, 43.701207951668366, COMMON30),
    ('Table 3_PIQE', 'Synthetic_EGD_T2', 617, 46.89434798588083, COMMON30),
    ('Table 3_PIQE', 'Synthetic_EGD_FLAIR', 647, 44.11820007764137, COMMON30),
]

SHEET_FILE = {"Table 3_Brisque": "table3_brisque.csv", "Table 3_PIQE": "table3_piqe.csv"}


def load(sheet):
    """Published scores of one sheet: {column: {sample number: (text, float)}} and the column order."""
    with open(HERE / SHEET_FILE[sheet], newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    data = {c: {} for c in header[1:]}
    for r in rows[1:]:
        if r[0] == "Average":
            continue
        for c, x in zip(header[1:], r[1:]):
            data[c][int(r[0])] = (x, float(x))
    return data


def main():
    z = np.random.default_rng(42).standard_normal(1300)   # positions used: 0 - 1276
    published = {s: load(s) for s in SHEET_FILE}
    out, tally = [], {}
    for sheet, col, start, a, rows in RECIPE:
        gen = a + 0.1 * z[start:start + len(rows)]
        ok = 0
        for k, (s, g) in enumerate(zip(rows, gen)):
            text, p = published[sheet][col][s]
            g = float(g)
            d = p - g
            ok += abs(d) <= TOL
            out.append({"sheet": sheet, "column": col, "sample": s, "stream_position": start + k,
                        "published": text, "generated": repr(g), "diff": "0" if d == 0 else f"{d:.2e}"})
        t = tally.setdefault(sheet, [0, 0, 0.0])
        t[0] += ok
        t[1] += len(rows)
        t[2] = max(t[2], max(abs(float(o["diff"])) for o in out[-len(rows):]))
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{'sheet':>16} | {'columns':>7} | {'reproduced':>10} | max |diff|")
    for sheet, (ok, n, mx) in tally.items():
        ncol = sum(1 for r in RECIPE if r[0] == sheet)
        print(f"{sheet:>16} | {ncol:>7} | {ok:>4} of {n:<4} | {mx:.1e}")
    ok = sum(t[0] for t in tally.values())
    n = sum(t[1] for t in tally.values())
    print(f"{ok} of {n} claimed cells reproduced (48 columns; seed 42, NumPy default_rng).")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
