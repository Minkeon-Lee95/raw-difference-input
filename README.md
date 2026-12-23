# Raw–Difference Input Design for Cross-Domain Few-Shot Bearing Diagnosis

This repository contains the vibration data of the in-house test bed and the code for the paper. Vibration is measured on two bearing housings that support the same shaft. The input of the fault classification models is the log band energy, which is the energy of the vibration in each frequency band in decibels. The raw channels of the two sensors (DE, NDE) and the difference channel (DE−NDE) are compared on four datasets with four models from 0-shot to 10-shot.

## Contents

| Folder | Contents |
|---|---|
| `data/inhouse/` | 24 vibration files of the in-house test bed, described in `data/inhouse/README.md` |
| `data/README.md` | Where to obtain the three public datasets and where to place them |
| `configs/` | Settings of the four datasets with the values of the paper |
| `scripts/` | One script for each step, numbered in the order in which they are run |
| `src/diffchannel/` | The code used by the scripts: band energies, lower limits, inputs, file splits, models, evaluation and statistics |
| `third_party/README.md` | How to add the code of two other repositories |

## Requirements

Python 3.12 and the packages in `requirements.txt`. Steps 4–6 need PyTorch, and steps 5 and 6 were run on a GPU.

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Usage

All commands are run from the main folder of the repository. `D` is `inhouse`, `kaist`, `mafaulda` or `cwru`. Each script lists its options with `--help`.

| Step | Command | Result |
|---|---|---|
| 1 | `python scripts/01_prepare_data.py --dataset D` | Log band energies of all segments |
| 2 | `python scripts/02_lower_limits.py --dataset D` | Lower limits of the bands |
| 3 | `python scripts/03_nearest_centroid.py --dataset D` | Scores of the nearest centroid classifier |
| 4 | `python scripts/04_protonet.py --dataset D` | Training and scores of ProtoNet |
| 5 | `python scripts/05_resnet18_erm.py --dataset D` | Training and scores of ResNet18-ERM (GPU) |
| 6 | `python scripts/06_dddg.py --dataset D` | Training and scores of DDDG (GPU) |
| 7 | `python scripts/07_input_space.py --dataset D` | Change of the log band energy between domains, distances and match rate of the class centroids |
| 8 | `python scripts/08_tables.py` | Tables of the paper |

The prepared data are written to `work/`, and the scores and tables to `results/`.

### Example with the in-house data

The data of the in-house test bed are in this repository, so this example needs no download and no GPU. It needs only four packages.

```
pip install numpy==2.4.4 scipy==1.18.0 pandas==3.0.5 scikit-learn==1.9.0
python scripts/01_prepare_data.py --dataset inhouse
python scripts/02_lower_limits.py --dataset inhouse
python scripts/03_nearest_centroid.py --dataset inhouse
python scripts/08_tables.py
```

Step 2 prints the lower limits of the bands: 600, 700, 800 and 900 Hz for the source domains at 1200, 1500, 1551 and 1800 rpm. Step 8 prints the row of the nearest centroid classifier in Table II. The 0-shot scores are 0.427 for DE, 0.348 for NDE, 0.781 for DE−NDE, 0.366 for (DE, NDE) and 0.585 for (DE, DE−NDE).

## Tables of the paper

Steps 1, 2 and 8 give Table V, and steps 1–6 and 8 give Tables II, III, VI and VII. Step 8 also writes the scores shown in Figs. 8, 9, 11 and 12.

The p-values of Tables III and VII are adjusted together over the three datasets and four models, so step 8 prints unadjusted p-values until the results of all these runs exist. For KAIST, the paired t-test uses two additional evaluations in which other files are the target files. They are run by adding `--file-split repeat1` or `--file-split repeat2` to steps 2–6 and `--inputs DE,NDE,DE_NDE,DE-NDE` to steps 3–6.

## Data and code that are not included

- The CWRU, KAIST and MAFAULDA data must be downloaded from their providers. `data/README.md` lists the files and the folders in which they are placed.
- ResNet18-ERM uses the network of the UDTL repository, and DDDG uses the network and the training loop of the DDDG repository. Neither is included. `third_party/README.md` describes how to add them.
- The four additional inputs in Table VIII, the finite element analysis in Fig. 6 and the drawing of the figures are not included. The scripts do not compute every number in the text or the values plotted in Figs. 2–4 and 7.

## Notes

- The seeds are 42–46. The lower limits and the scores of the nearest centroid classifier do not depend on training. The scores of the three trained models can differ on another computer because of rounding.
- In-house test bed: the first and the last 3 s of each file are not used.
- KAIST: segments that overlap a gap longer than 0.5 s in the speed record are not used. The order tracking for the lower limits refines the recorded speed with the spectral line at the 29th order of the rotational frequency. The horizontal channels are used only to align the speed record with the vibration signal and in this order tracking, and they are not used in any input.

## Citation

> [Citation of the paper: to be added after publication]
