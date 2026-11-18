# Reproducing data in "Categorical and phenotypic image synthetic learning as an alternative to federated learning" with a random number generator

**Summary**

- In the paper's Source Data workbook, sheets `Table 3_Brisque` and `Table 3_PIQE`, **2,299 of the 14,400 per-sample image-quality scores** equal `a + 0.1 × z`, where `z` is the standard-normal stream of NumPy's `default_rng(42)` and `a` is a constant for each of the 48 columns (1,291 BRISQUE cells and 1,008 PIQE cells; every cell to within 1.5 × 10⁻¹⁴).
- The paper presents these scores as image-quality metrics ("We computed these metrics on 300 synthetic and 300 real samples for each dataset and MRI sequence"), and Table 3 reports their means. Nothing in the article says that any of the scores were simulated, filled in or generated.
- The other cells in the same columns behave differently: in the BRISQUE sheet they are float32 values with a standard deviation of 4.7–12.8 points, while the matched cells have a standard deviation of 0.1 and are stored as full doubles.
- The matched cells are included in the 300-sample means that give all 48 printed Table 3 values. Without them, 41 of the 48 printed values would change at one decimal; the real-versus-synthetic comparisons in the text would not.

## Paper

Truong N. C. D., Bangalore Yogananda C. G., Wagner B. C., Holcomb J. M., Reddy D. D., Saadat N., Bowerman J., Hatanpaa K. J., Patel T. R., Fei B., Lee M. D., Jain R., Bruce R. J., Madhuranthakam A. J., Pinho M. C., Maldjian J. A. "Categorical and phenotypic image synthetic learning as an alternative to federated learning." *Nature Communications* 2025; 16: 9384. [doi:10.1038/s41467-025-64385-z](https://doi.org/10.1038/s41467-025-64385-z) · [Europe PMC](https://europepmc.org/article/PMC/PMC12550077).

## Table and dataset

The paper trains latent diffusion models to generate synthetic brain MRI. Table 3 compares real and synthetic images with two no-reference image-quality metrics. Its caption reads "Comparison of image quality between real and synthetic samples using no-reference image quality assessment metrics: Blind/Referenceless Image Spatial Quality Evaluator (Brisque) and Perception-based Image Quality Evaluator (PIQE)". The Results text says: "We computed these metrics on 300 synthetic and 300 real samples for each dataset and MRI sequence." The table gives one mean per dataset (TCGA, UTSW, EGD), real or synthetic, and sequence (T1, T1C, T2, FLAIR), for each metric. Its note says "Source data are provided as a Source Data file."

The Source Data file (`41467_2025_64385_MOESM4_ESM.xlsx`) has the two sheets `Table 3_Brisque` and `Table 3_PIQE`. Each has 300 sample rows, 24 columns named `Real_TCGA_T1` ... `Synthetic_EGD_FLAIR`, and an `Average` row. `table3_brisque.csv` and `table3_piqe.csv` transcribe them (`transcribe.py`). The paper's Methods and Results describe no step that generates, fills in or imputes scores.

## Finding

Draw one stream and, for each column, give a fixed list of sample rows the values `a + 0.1 × z`, taken in order:

```python
import numpy as np
z = np.random.default_rng(42).standard_normal(1300)
# column "Real_TCGA_T1", BRISQUE sheet: a = 58.6770879112666, stream positions 0-114
score[rows] = 58.6770879112666 + 0.1 * z[0:115]     # rows: 13 rows below 199, then samples 199-300
```

- **BRISQUE sheet: 1,291 cells in all 24 columns.** Real TCGA has 115 cells per column (116 in T1C), Real UTSW 65, Real EGD 52 or 53, and every Synthetic column 30. In each dataset the four sequences use consecutive stream blocks (T1, T1C, T2, FLAIR). The blocks start at position 0 for Real TCGA and at 317 for all other groups, so the three datasets reuse the same draws.
- **PIQE sheet: 1,008 cells in all 24 columns.** Real TCGA has the 102 samples 199–300 per column. Every other column has the same 30 rows (18, 38, 41, ..., 299) that the BRISQUE sheet generates in all of its Synthetic columns. Blocks start at 557 (Synthetic), 647 (Real EGD), 697 (Real UTSW) and 869 (Real TCGA).
- The sample numbers are those of the sheet; the 30 shared rows are contained in the Real UTSW and Real EGD row sets, which share 33 rows (see `checks.py`).
- Each column's constant `a` differs from the printed Table 3 value by between −5.4 and +3.9 points. `a` is a fitted constant: only 4 of 48 are within 0.05 of the printed value.
- **What is tested.** The rows and `a` are read from the data. The test is that each block of 30–116 cells then lies on `a + 0.1 z` for consecutive standard-normal draws of seed 42, to 1.5 × 10⁻¹⁴.

Run `python replay.py` (NumPy only). It writes `compare.csv` and prints, with exit status 0:

```
2299 of 2299 claimed cells reproduced (48 columns; seed 42, NumPy default_rng).
```

## Published vs generated values

First two and last sample of selected blocks; `compare.csv` has all 2,299 cells.

<table>
<tr><th>sheet</th><th>column</th><th>sample</th><th>stream position</th><th>published</th><th>generated</th><th>published &minus; generated</th></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_T1</td><td>10</td><td>0</td><td>58.70755961924204</td><td>58.70755961924204</td><td>0</td></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_T1</td><td>13</td><td>1</td><td>58.57308950064255</td><td>58.57308950064255</td><td>7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_T1</td><td>300</td><td>114</td><td>58.68430086203798</td><td>58.68430086203799</td><td>-7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_FLAIR</td><td>10</td><td>346</td><td>59.63652063911554</td><td>59.63652063911554</td><td>0</td></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_FLAIR</td><td>13</td><td>347</td><td>59.75472161391399</td><td>59.75472161391399</td><td>7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Real_TCGA_FLAIR</td><td>300</td><td>460</td><td>59.72702180278041</td><td>59.72702180278041</td><td>7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Real_UTSW_T1</td><td>5</td><td>317</td><td>59.97025441571828</td><td>59.97025441571829</td><td>-7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Real_UTSW_T1</td><td>12</td><td>318</td><td>60.1389551915078</td><td>60.1389551915078</td><td>0</td></tr>
<tr><td>BRISQUE</td><td>Real_UTSW_T1</td><td>299</td><td>381</td><td>60.17095186653437</td><td>60.17095186653437</td><td>0</td></tr>
<tr><td>BRISQUE</td><td>Synthetic_EGD_T2</td><td>18</td><td>377</td><td>42.8022291510103</td><td>42.8022291510103</td><td>0</td></tr>
<tr><td>BRISQUE</td><td>Synthetic_EGD_T2</td><td>38</td><td>378</td><td>43.16300681636866</td><td>43.16300681636866</td><td>-7.11e-15</td></tr>
<tr><td>BRISQUE</td><td>Synthetic_EGD_T2</td><td>299</td><td>406</td><td>42.99082716348414</td><td>42.99082716348414</td><td>0</td></tr>
<tr><td>PIQE</td><td>Real_TCGA_T1</td><td>199</td><td>869</td><td>40.87773137733522</td><td>40.87773137733522</td><td>7.11e-15</td></tr>
<tr><td>PIQE</td><td>Real_TCGA_T1</td><td>200</td><td>870</td><td>40.91027653283388</td><td>40.91027653283388</td><td>7.11e-15</td></tr>
<tr><td>PIQE</td><td>Real_TCGA_T1</td><td>300</td><td>970</td><td>40.8541105294544</td><td>40.8541105294544</td><td>7.11e-15</td></tr>
<tr><td>PIQE</td><td>Synthetic_TCGA_T1</td><td>18</td><td>557</td><td>47.22592447516094</td><td>47.22592447516093</td><td>7.11e-15</td></tr>
<tr><td>PIQE</td><td>Synthetic_TCGA_T1</td><td>38</td><td>558</td><td>47.20470356345861</td><td>47.20470356345861</td><td>0</td></tr>
<tr><td>PIQE</td><td>Synthetic_TCGA_T1</td><td>299</td><td>586</td><td>47.21148927027578</td><td>47.21148927027578</td><td>-7.11e-15</td></tr>
<tr><td>PIQE</td><td>Real_EGD_T1</td><td>18</td><td>647</td><td>45.62395219853541</td><td>45.62395219853541</td><td>0</td></tr>
<tr><td>PIQE</td><td>Real_EGD_T1</td><td>38</td><td>648</td><td>45.81345842938386</td><td>45.81345842938386</td><td>-7.11e-15</td></tr>
<tr><td>PIQE</td><td>Real_EGD_T1</td><td>299</td><td>676</td><td>46.03527958735454</td><td>46.03527958735454</td><td>-7.11e-15</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Storage.** In the BRISQUE sheet 5,908 cells are exactly float32 values; 1,292 are not, and 1,291 of those are the matched cells (the other is listed under "Not explained"). In the PIQE sheet every cell is a full double.
2. **Row pattern.** The same 30 rows are matched in all 12 Synthetic columns of the BRISQUE sheet and in all 20 non-Real-TCGA columns of the PIQE sheet. In Real TCGA the BRISQUE sheet has samples 199–300 plus 13 rows below 199 (10, 13, ..., 172) in every sequence, and sample 112 in T1C only.
3. **Spread.** Matched cells have a standard deviation of 0.078–0.115 (median 0.10 in both sheets). The other cells have 4.7–12.8 (BRISQUE) and 3.9–11.9 (PIQE). In 20 of 24 columns of each sheet the matched cells' mean lies more than three of their own standard deviations from the mean of the other cells.
4. **Table 3.** All 48 printed values equal the mean of the column's 300 cells rounded to one decimal, and the sheet's `Average` row equals that mean.
5. **Sensitivity.** Computed without the matched cells, 41 of 48 means would round to a different printed value (largest change of a mean 0.61, median 0.21). The ordering of real and synthetic means is the same in all 24 dataset-by-sequence pairs, so the text's statements on which images score lower are unaffected.
6. **Stream layout.** The four blocks of a group are contiguous in each sheet. A group's PIQE blocks start 120 draws after the end of its BRISQUE blocks for Synthetic (437 to 557), Real UTSW (577 to 697) and Real EGD (527 to 647).

## Not explained

- **Origin of the constants `a` and of the row choices.** Neither follows from the printed table. Whether the row sets were themselves drawn from the same seed was not established.
- **Stream positions.** Why blocks begin at 0, 317, 557, 647, 697 and 869, and why 120 draws separate the BRISQUE and PIQE blocks of three groups, is not known.
- **PIQE Real TCGA.** The 13 stream positions before each PIQE block (14 in T1C), for example 856–868 before T1, are not used by any cell. The PIQE cells in the rows below 199 that the BRISQUE sheet matches are not equal to `a + 0.1 z` at those positions (`checks.py`, item 8).
- **Cells not matched.** 5,909 BRISQUE and 6,192 PIQE cells. `rngdetect screen` of each sheet's unmatched cells (`screen/`) found no generator match in either sheet (the screen was run without `--deep`; a `--deep` run did not finish within its 600 s limit, so deeper matches are not excluded). BRISQUE sample 300 of `Synthetic_UTSW_T1C` (40.7818501281738) is a double that is 3 × 10⁻⁸ (relative) from a float32 value and is not on the stream.
- The numeric columns of Table 4, Table S4 and Figure S1 were screened as well (`screen/`, with `--deep`) and gave no generator match; the screen found no testable sequence in Figure 3 (ROC points). Table 4 and Table S4 hold classifier probabilities at three decimals and Figure S1 SSIM scores; none holds image-quality scores.

## Open checks

- Whether the Code Ocean capsule cited in the paper ("All source code, configuration files, and training scripts used in this study are available in the Code Ocean capsule with 10.24433/CO.4976589.v1.") produces Table 3 and shows where the matched cells come from. It was not fetched.
- Whether the BRISQUE and PIQE scores are available per image outside the Source Data file. No preprint or earlier version of the paper was found by a web search.
- Whether a data-handling step (for example filling or replacing scores) took place that the article does not describe.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-11).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_Brisque], column 'Real_TCGA_T1C' | `rng = np.random.default_rng(42)`, then `rng.normal(56.50609864, 0.1, 231)` | — | 129–230 | 102 of 102 |
| F1B2 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_Brisque], column 'Real_TCGA_T2' | `rng = np.random.default_rng(42)`, then `rng.normal(57.63452658, 0.1, 346)` | — | 244–345 | 102 of 102 |
| F1B3 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_Brisque], column 'Real_TCGA_FLAIR' | `rng = np.random.default_rng(42)`, then `rng.normal(59.69563098, 0.1, 461)` | — | 359–460 | 102 of 102 |
| F1B4 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_Brisque], column 'Real_TCGA_T1' | `rng = np.random.default_rng(42)`, then `rng.normal(58.67708791, 0.1, 115)` | — | 13–114 | 102 of 102 |
| F2B1 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_PIQE], column 'Real_TCGA_T1' | `rng = np.random.default_rng(42)`, then `rng.normal(40.882390104, 0.1, 971)` | — | 869–970 | 102 of 102 |
| F2B2 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_PIQE], column 'Real_TCGA_T1C' | `rng = np.random.default_rng(42)`, then `rng.normal(39.49571035, 0.1, 1073)` | — | 971–1072 | 102 of 102 |
| F2B3 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_PIQE], column 'Real_TCGA_T2' | `rng = np.random.default_rng(42)`, then `rng.normal(42.421834185, 0.1, 1175)` | — | 1073–1174 | 102 of 102 |
| F2B4 | 41467_2025_64385_MOESM4_ESM.xlsx [Table 3_PIQE], column 'Real_TCGA_FLAIR' | `rng = np.random.default_rng(42)`, then `rng.normal(42.42649246, 0.1, 1277)` | — | 1175–1276 | 102 of 102 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `table3_brisque.csv`, `table3_piqe.csv` | the two Source Data sheets, transcribed (300 samples and the `Average` row) |
| `transcribe.py` | optional: rebuilds the two CSVs from the workbook (needs `openpyxl` and `sources/`) |
| `replay.py` | regenerates the 2,299 cells with NumPy and compares each; writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | sheet, column, sample, stream position, published, generated, difference |
| `checks.py` | checks that need no generator (storage, row pattern, Table 3 means, sensitivity) |
| `screen/` | `rngdetect screen` inputs and outputs for the unmatched cells and the other sheets |
| `requirements.txt`, `.gitignore` | `numpy`; `sources/` is not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "This research was supported by the NIH/NCI R01CA260705 (J.A.M.)."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
