# In-house test bed data

The files contain the vibration of two bearing housings that support one shaft. An eccentric device is installed between the two housings. The data have three classes and four rotational speeds, and each class was measured twice at each speed, which gives 24 files.

## Measurement

| Item | Value |
|---|---|
| Bearing | 6302-B-2Z-L278, one in each housing. The bearing in the housing on the motor side is the test bearing. |
| Accelerometer | UNS1100 (USENS), triaxial, on the top surface of each housing |
| Data acquisition module | NI 9230 |
| Direction | Vertical (Z-axis) |
| Sampling rate | 12 800 Hz |
| Unit | g |
| Load | None |
| Nominal rotational speed | 1200, 1500, 1551 and 1800 rpm |

The classes are normal (`normal`), outer race fault of the test bearing (`outer_race_fault`) and eccentricity (`eccentricity`). In the eccentricity class, an unbalance mass is added to the eccentric device. The outer race fault class was measured after the housing on the motor side was replaced together with the bearing. During this replacement, the housing with the NDE sensor was also disassembled and reassembled, and the DE sensor was mounted again at the same location.

## Files

Each file is named `<class>_<nominal speed>rpm_<measurement>.npz` and contains one measurement.

| Array | Type | Contents |
|---|---|---|
| `de` | float32, one-dimensional | Acceleration in g, sensor on the housing on the motor side (DE) |
| `nde` | float32, one-dimensional | Acceleration in g, sensor on the other housing (NDE) |
| `sampling_rate_hz` | float64 | 12 800 |

The two signals of a file were recorded together and have the same length. The values are those of the original recordings in single precision. `files.csv` lists the class, the nominal speed, the measurement (1 or 2), the number of samples, the duration and the SHA-256 checksum of each file.

```python
import numpy as np

with np.load("data/inhouse/normal_1200rpm_1.npz") as z:
    de, nde, fs = z["de"], z["nde"], float(z["sampling_rate_hz"])
```
