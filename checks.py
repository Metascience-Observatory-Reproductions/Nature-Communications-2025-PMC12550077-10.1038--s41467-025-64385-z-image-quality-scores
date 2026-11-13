"""Consistency checks on the two Table 3 sheets that need no random generator.

Uses only numpy and the transcribed sheets (table3_brisque.csv, table3_piqe.csv). It imports the
row lists and constants of replay.py only to compare them with what the data show by themselves.

Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np

import replay

HERE = Path(__file__).resolve().parent
MODS = ["T1", "T1C", "T2", "FLAIR"]
GROUPS = ["Real_TCGA", "Synthetic_TCGA", "Real_UTSW", "Synthetic_UTSW", "Real_EGD", "Synthetic_EGD"]

# Table 3 of the paper (XML, table Tab3), "Brisque" T1 T1C T2 FLAIR then "PIQE" T1 T1C T2 FLAIR
PRINTED = {
    "Real_TCGA": [58.7, 56.5, 57.7, 59.7, 41.6, 40.5, 42.9, 42.8],
    "Synthetic_TCGA": [52.6, 53.7, 51.3, 53.2, 48.9, 46.3, 47.8, 46.4],
    "Real_UTSW": [59.6, 57.8, 57.1, 60.2, 42.9, 41.4, 43.1, 42.8],
    "Synthetic_UTSW": [50.3, 52.0, 48.2, 48.4, 47.3, 44.0, 46.1, 44.3],
    "Real_EGD": [59.1, 57.5, 56.4, 58.1, 48.2, 43.9, 46.0, 41.4],
    "Synthetic_EGD": [45.4, 44.3, 42.5, 43.0, 46.9, 42.1, 44.9, 42.5],
}


def load(name):
    with open(HERE / f"table3_{name}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0][1:]
    v = np.array([[float(x) for x in r[1:]] for r in rows[1:301]])
    avg = np.array([float(x) for x in rows[301][1:]])
    assert rows[301][0] == "Average" and [int(r[0]) for r in rows[1:301]] == list(range(1, 301))
    return header, v, avg


hb, VB, avgB = load("brisque")
hp, VP, avgP = load("piqe")
assert hb == hp
cols = hb
recipe = {(s, c): (start, a, rows) for s, c, start, a, rows in replay.RECIPE}
gen = {s: np.zeros((300, 24), bool) for s in replay.SHEET_FILE}
for (s, c), (start, a, rows) in recipe.items():
    gen[s][np.array(rows) - 1, cols.index(c)] = True
GB, GP = gen["Table 3_Brisque"], gen["Table 3_PIQE"]

print("1. Numeric storage of the cells")
rel = np.abs(VB - VB.astype(np.float32).astype(np.float64)) / np.abs(VB)
is32 = rel <= 1e-12
print(f"   BRISQUE: {is32.sum()} of 7200 cells are exactly a float32 value (to 15 printed digits); "
      f"{(~is32).sum()} are not.")
print(f"            largest deviation from float32 among the float32 cells {rel[is32].max():.1e}; "
      f"smallest among the others {rel[~is32].min():.1e}")
extra = np.argwhere(~is32 & ~GB)
print(f"            {int((~is32 & GB).sum())} of the {int((~is32).sum())} non-float32 cells are cells that replay.py "
      f"generates; the others are listed below, and no generated cell is a float32 value: {bool(not (is32 & GB).any())}")
for i, j in extra:
    print(f"            not generated: sample {i + 1}, column {cols[j]}, value {VB[i, j]!r} "
          f"({rel[i, j]:.1e} from the nearest float32)")
rel_p = np.abs(VP - VP.astype(np.float32).astype(np.float64)) / np.abs(VP)
print(f"   PIQE: {(rel_p <= 1e-12).sum()} of 7200 cells are float32 values; all cells are full doubles.")

print("\n2. Which rows are generated")
c30 = replay.COMMON30
same = all(sorted(np.where(GB[:, cols.index(f"{g}_{m}")])[0] + 1) == c30
           for g in ("Synthetic_TCGA", "Synthetic_UTSW", "Synthetic_EGD") for m in MODS)
print(f"   the same 30 rows ({c30[0]}, {c30[1]}, ..., {c30[-1]}) are generated in all 12 Synthetic columns of "
      f"the BRISQUE sheet: {same}")
same = all(sorted(np.where(GP[:, cols.index(f"{g}_{m}")])[0] + 1) == c30
           for g in GROUPS if g != "Real_TCGA" for m in MODS)
print(f"   and in all 20 non-Real-TCGA columns of the PIQE sheet: {same}")
print(f"   Real UTSW (65 rows, all 4 modalities) contain those 30: {set(c30) <= set(replay.UTSW65)}; "
      f"Real EGD (52 rows, +1 row in T1C and in T2) contain them: {set(c30) <= set(replay.EGD52)}; "
      f"rows shared by Real UTSW and Real EGD: {len(set(replay.UTSW65) & set(replay.EGD52))}")
print(f"   Real TCGA, BRISQUE: rows 199-300 (102) plus {len(replay.HEAD13)} rows below 199 "
      f"({replay.HEAD13[0]} ... {replay.HEAD13[-1]}) in every modality, plus row 112 in T1C only; "
      f"the PIQE sheet has rows 199-300 only.")
tail = [np.where(GB[:, cols.index(f'Real_{d}_{m}')])[0] + 1 for d in ("UTSW", "EGD") for m in MODS]
print(f"   rows 199-300 generated per Real UTSW / Real EGD column (BRISQUE): "
      f"{sorted({int((t >= 199).sum()) for t in tail[:4]})} / {sorted({int((t >= 199).sum()) for t in tail[4:]})}")

print("\n3. Spread of the generated cells against the other cells (SD, in score units)")
for name, V, G in (("BRISQUE", VB, GB), ("PIQE", VP, GP)):
    sg = [V[G[:, j], j].std(ddof=1) for j in range(24)]
    so = [V[~G[:, j], j].std(ddof=1) for j in range(24)]
    print(f"   {name}: generated cells SD {min(sg):.3f}-{max(sg):.3f} (median {np.median(sg):.3f}); "
          f"other cells SD {min(so):.2f}-{max(so):.2f} (median {np.median(so):.2f})")
    far = sum(abs(V[G[:, j], j].mean() - V[~G[:, j], j].mean()) > 3 * V[G[:, j], j].std(ddof=1) for j in range(24))
    print(f"            columns where the generated cells' mean differs from the other cells' mean by "
          f"more than 3 of their own SDs: {far} of 24")

print("\n4. Table 3 of the paper against the sheets' means over all 300 samples")
n_ok = 0
for s, V, avg, off in (("BRISQUE", VB, avgB, 0), ("PIQE", VP, avgP, 4)):
    for g in GROUPS:
        for k, m in enumerate(MODS):
            j = cols.index(f"{g}_{m}")
            n_ok += round(V[:, j].mean(), 1) == PRINTED[g][off + k] and abs(avg[j] - V[:, j].mean()) < 1e-9
print(f"   {n_ok} of 48 printed values equal the mean of the column's 300 cells rounded to one decimal "
      f"(and the sheet's own 'Average' row equals that mean)")

print("\n5. Sensitivity: the same means without the generated cells")
changed, order_same, n_ord = [], 0, 0
shift = []
for s, V, G, off in (("BRISQUE", VB, GB, 0), ("PIQE", VP, GP, 4)):
    for g in GROUPS:
        for k, m in enumerate(MODS):
            j = cols.index(f"{g}_{m}")
            m2 = V[~G[:, j], j].mean()
            shift.append(abs(m2 - V[:, j].mean()))
            if round(m2, 1) != PRINTED[g][off + k]:
                changed.append((s, g, m))
    for d in ("TCGA", "UTSW", "EGD"):
        for m in MODS:
            jr, js = cols.index(f"Real_{d}_{m}"), cols.index(f"Synthetic_{d}_{m}")
            n_ord += 1
            order_same += (V[:, jr].mean() < V[:, js].mean()) == (V[~G[:, jr], jr].mean() < V[~G[:, js], js].mean())
print(f"   {len(changed)} of 48 printed values would change at one decimal "
      f"(largest change of a mean {max(shift):.2f}, median {np.median(shift):.2f})")
print(f"   the real-versus-synthetic ordering of the means is the same with and without the generated "
      f"cells in {order_same} of {n_ord} dataset-by-sequence pairs")

print("\n6. Stream positions used (replay.py), per sheet and dataset group")
for s in replay.SHEET_FILE:
    for grp in ("Real_TCGA", "Synthetic", "Real_UTSW", "Real_EGD"):
        items = [(c, st, len(r)) for (ss, c), (st, a, r) in recipe.items()
                 if ss == s and (c.startswith(grp) if grp != "Synthetic" else c.startswith("Synthetic"))]
        if grp == "Synthetic":
            starts = sorted({(c.split("_")[-1], st, n) for c, st, n in items})
            print(f"   {s:>15} {grp:>10}: all three datasets, modalities at "
                  + ", ".join(f"{m} {st}-{st + n - 1}" for m, st, n in starts))
        else:
            print(f"   {s:>15} {grp:>10}: "
                  + ", ".join(f"{c.split('_')[-1]} {st}-{st + n - 1}" for c, st, n in items))
print("   stream positions are counted in standard normal draws from np.random.default_rng(42)")

print("\n7. The constants a against the printed means")
diffs = []
for (s, c), (start, a, rows) in recipe.items():
    g, m = c.rsplit("_", 1)
    p = PRINTED[g][(0 if s == "Table 3_Brisque" else 4) + MODS.index(m)]
    diffs.append(a - p)
print(f"   a minus the printed Table 3 value: {min(diffs):+.2f} to {max(diffs):+.2f}; "
      f"{sum(abs(d) < 0.05 for d in diffs)} of 48 within 0.05")
print("   (a is a free constant of each column in replay.py; its origin is not explained)")

print("\n8. Layout between the BRISQUE and PIQE blocks, and the 13 head rows of Real TCGA (uses the seed-42 stream)")
for g, nb in (("Synthetic", 360), ("Real_UTSW", 260), ("Real_EGD", 210)):
    cs = [c for (s, c) in recipe if s == "Table 3_Brisque" and c.startswith(g)]
    pc = [c for (s, c) in recipe if s == "Table 3_PIQE" and c.startswith(g)]
    end = max(recipe[("Table 3_Brisque", c)][0] + len(recipe[("Table 3_Brisque", c)][2]) for c in cs)
    start = min(recipe[("Table 3_PIQE", c)][0] for c in pc)
    print(f"   {g:>9}: BRISQUE blocks end before position {end}, PIQE blocks start at {start} (gap {start - end})")
z = np.random.default_rng(42).standard_normal(1300)
for c in ("Real_TCGA_T1", "Real_TCGA_T1C", "Real_TCGA_T2", "Real_TCGA_FLAIR"):
    start, a, rows = recipe[("Table 3_PIQE", c)]
    j = cols.index(c)
    hr = sorted(replay.HEAD13 + ([112] if c.endswith("_T1C") else []))
    head = np.array(hr) - 1
    d = VP[head, j] - (a + 0.1 * z[start - len(hr):start])
    print(f"   PIQE {c}: {len(hr)} head rows against a + 0.1*z[{start - len(hr)}:{start}]: smallest |difference| {np.abs(d).min():.2f}, "
          f"cells equal within 1e-9: {int((np.abs(d) < 1e-9).sum())}")
