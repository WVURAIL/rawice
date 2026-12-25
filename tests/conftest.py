import os

os.environ.setdefault("MPLBACKEND", "Agg")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

START = 1664640000.0  # 2022-10-01 16:00:00 UTC


@pytest.fixture
def write_file(tmp_path):
    """Return a function that writes a small file like the ones of an ICE board.

    Each entry of values becomes one snapshot in which all 2048 samples have that value.
    """

    def write(name, values, inputs=None, counts=None, times=None):
        number = len(values)
        inputs = np.array([[0, 0, 0]] * number if inputs is None else inputs, dtype=np.uint8)
        times = START + np.arange(number) if times is None else np.asarray(times)
        timestamp = np.zeros((number, 1), dtype=[("fpga_count", "<u8"), ("ctime", "<f8")])
        timestamp["fpga_count"][:, 0] = 100 * np.arange(1, number + 1) if counts is None else counts
        timestamp["ctime"][:, 0] = times

        path = tmp_path / name
        with h5py.File(path, "w") as output:
            output.create_group("index_map").create_dataset("timestream", data=np.arange(2048))
            for column, key in enumerate(("crate", "slot", "adc_input")):
                output.create_dataset(key, data=inputs.reshape(number, 3)[:, [column]])
            output.create_dataset("timestamp", data=timestamp)
            output.create_dataset(
                "timestream",
                data=np.repeat(np.array(values, dtype=np.int8)[:, None], 2048, axis=1),
            )
        saved = times[0] if number else START
        os.utime(path, (saved, saved))
        return path

    return write


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
