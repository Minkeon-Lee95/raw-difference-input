"""The five inputs."""
import numpy as np
from sklearn.preprocessing import StandardScaler

SENSOR_INDEX = {"DE": 0, "NDE": 1}


# Always from the dB values, before the standardization. Afterwards the speed term of Eq. (5) no longer cancels.
def difference(x):
    return (x[:, 0, :] - x[:, 1, :]).astype(np.float32)


class InputBuilder:
    """Standardizes each band with the mean and std of the training files."""

    def __init__(self, x_train):
        self.scaler = {name: StandardScaler().fit(x_train[:, i, :]) for name, i in SENSOR_INDEX.items()}
        self.scaler["DE-NDE"] = StandardScaler().fit(difference(x_train))

    def __call__(self, x, input_name):
        # x is [segments, DE/NDE, bands] in dB
        channels = []
        for name in input_name.split("_"):
            values = difference(x) if name == "DE-NDE" else x[:, SENSOR_INDEX[name], :]
            channels.append(self.scaler[name].transform(values))
        return np.ascontiguousarray(np.stack(channels, axis=1), dtype=np.float32)


def channel_count(input_name):
    return len(input_name.split("_"))
