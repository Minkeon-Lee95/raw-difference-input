# Public datasets

The three public datasets are not included. Download them from their providers, observe their terms of use and place the files as shown below. Step 1 reads `data/<dataset>/`. Other locations are given with `--raw`, for example `python scripts/01_prepare_data.py --dataset kaist --raw /path/to/kaist`.

## CWRU

Provider: Case Western Reserve University Bearing Data Center, https://engineering.case.edu/bearingdatacenter/download-data-file

Forty `.mat` files are placed in `data/cwru/` under their official numbers, for example `data/cwru/105.mat`. The numbers in each cell are for motor loads of 0, 1, 2 and 3 hp (1797, 1772, 1750 and 1730 rpm).

| Data | 0.007 in | 0.014 in | 0.021 in |
|---|---|---|---|
| Inner race fault, 12 kHz, drive end | 105, 106, 107, 108 | 169, 170, 171, 172 | 209, 210, 211, 212 |
| Ball fault, 12 kHz, drive end | 118, 119, 120, 121 | 185, 186, 187, 188 | 222, 223, 224, 225 |
| Outer race fault at the 6 o'clock position, 12 kHz, drive end | 130, 131, 132, 133 | 197, 198, 199, 200 | 234, 235, 236, 237 |

The normal data 97, 98, 99 and 100 (48 kHz) are used only for the lower limits. The variables `X105_DE_time` and `X105_FE_time` are read as DE and NDE, with the number of the file in the name. Step 1 compares the number of samples of each fault file with the value in `configs/cwru.toml` and stops if they differ.

## KAIST

Data article: W. Jung et al., "Vibration, acoustic, temperature, and motor current dataset of rotating machine under varying operating conditions for fault diagnosis," Data Brief, vol. 48, 2023, Art. no. 109049, https://doi.org/10.1016/j.dib.2023.109049

The data with varying rotational speed are provided in three parts on Mendeley Data (10.17632/vxkj334rzv, 10.17632/x3vhp8t6hg and 10.17632/j8d8pfkvj2). The following 56 files are placed in `data/kaist/`. They can stay in the subfolders of the download.

```
vibration_<class>_<i>.csv     columns bearingA_x, bearingA_y, bearingB_x, bearingB_y
rpm_<class>_<i>.csv           columns time, rpm
<class> = normal, outer, ball, inner        <i> = 0 to 6
```

`bearingB_y` is DE and `bearingA_y` is NDE. If a vibration file has been saved as a NumPy array with the same columns and the same name (`.npy`), the array is read instead of the csv file, which is faster.

## MAFAULDA

Provider: Signals, Multimedia, and Telecommunications Laboratory, Federal University of Rio de Janeiro, https://www02.smt.ufrj.br/~offshore/mfs/page_01.html

The following folders are placed in `data/mafaulda/`. The file names are the rotational frequencies in Hz.

```
normal/*.csv
underhang/outer_race/0g/*.csv
underhang/cage_fault/0g/*.csv
underhang/ball_fault/0g/*.csv
```

Columns 3 and 6, counted from 0, are the tangential directions of the underhang and the overhang bearing housing and are read as DE and NDE. Of the files in these folders, 71 are used. Step 1 selects them from the rotational frequencies.

The provider gives a sampling rate of 50 kHz, but `configs/mafaulda.toml` uses `sampling_rate_hz = 51200` because the second harmonic of the 60-Hz power supply (120 Hz) appears at 117.19 Hz in the spectra when 50 kHz is assumed, which corresponds to 120 Hz at 51.2 kHz.
