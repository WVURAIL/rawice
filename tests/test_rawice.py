"""Tests of rawice.py, with small made-up files."""

import io
import os

import h5py
import numpy as np
import pytest

import rawice
from conftest import START


# Reading a file


def test_times_are_utc(write_file):
    data = rawice.raw_acq(write_file("times.h5", [10, 10]))

    assert data.start_time == "2022-10-01T16:00:00+00:00"
    assert data.end_time == "2022-10-01T16:00:01+00:00"


@pytest.mark.parametrize("counts, expected", [([100, 100], 1), ([100, 100, 200, 200], 2)])
def test_snapshots_with_the_same_count_are_one_time(write_file, counts, expected):
    times = START + np.array(counts) / 100
    data = rawice.raw_acq(write_file("counts.h5", [10] * len(counts), counts=counts, times=times))

    assert data.num_timestamps == expected
    np.testing.assert_array_equal(data.adc_record_ctime, np.unique(times))


def test_empty_file_gives_a_clear_error_and_is_closed(monkeypatch, write_file):
    path = write_file("empty.h5", [])
    opened = h5py.File(path, "r")
    monkeypatch.setattr(rawice.h5py, "File", lambda *args: opened)

    with pytest.raises(ValueError, match="contains no frames"):
        rawice.raw_acq(path)
    assert not opened.id.valid


# Checking an input


def test_input_is_crate_slot_input(write_file):
    inputs = [[0, 0, 2], [0, 1, 2], [1, 0, 2], [0, 0, 3]]
    data = rawice.raw_acq(write_file("inputs.h5", [10, 20, 30, 40], inputs))

    for selected, expected in zip(inputs, [10, 20, 30, 40]):
        one = data.check_input(selected)
        np.testing.assert_array_equal(one.time_streams[:, 0], [expected])
        np.testing.assert_array_equal(one.rms, [expected])


def test_a_second_file_does_not_change_the_first(write_file):
    first = rawice.raw_acq(write_file("first.h5", [10, 10]))
    one = first.check_input([0, 0, 0])
    second = rawice.raw_acq(write_file("second.h5", [50, 50]))

    np.testing.assert_array_equal(first.timestream[:, 0], [10, 10])
    np.testing.assert_array_equal(first.check_input([0, 0, 0]).time_streams[:, 0], [10, 10])
    one.get_timestream_for_input()
    np.testing.assert_array_equal(one.time_streams[:, 0], [10, 10])
    np.testing.assert_array_equal(second.check_input([0, 0, 0]).time_streams[:, 0], [50, 50])


def test_iceboard_draws_the_inputs_of_its_own_board_and_file(monkeypatch, write_file):
    boards = [(0, 0), (0, 1), (1, 0)]
    inputs = [[crate, slot, number] for crate, slot in boards for number in range(16)]
    first = rawice.raw_acq(write_file("boards.h5", list(range(48)), inputs))
    rawice.raw_acq(write_file("other.h5", [90] * 16, inputs[16:32]))
    drawn = []
    histogram = np.histogram

    def record(values, *args, **kwargs):
        drawn.append(np.unique(values).tolist())
        return histogram(values, *args, **kwargs)

    monkeypatch.setattr(rawice.np, "histogram", record)
    monkeypatch.setattr(rawice.plt, "show", lambda: None)
    first.check_iceboard(0, 1)

    assert drawn == [[value] for value in range(16, 32)]


# Fitting a sine wave


@pytest.mark.parametrize("frames, samples", [(1, 2048), (3, 8), (2049, 8)])
def test_curve_fit_uses_every_frame_and_sample(monkeypatch, write_file, frames, samples):
    one = rawice.raw_acq(write_file("curve.h5", [10])).check_input([0, 0, 0])
    one.time_streams = np.ones((frames, samples))
    calls = []

    def fit(function, x, y, sigma, **kwargs):
        assert len(x) == len(y) == len(sigma)
        calls.append(len(y))
        return np.array([2.0, 1.0, 1.0 + 0.0001 * len(calls), 0.0]), np.eye(4)

    monkeypatch.setattr(rawice, "curve_fit", fit)
    one.get_curve_fit()

    assert calls == [samples] * frames
    assert len(one.phase) == len(one.tau_shift) == frames
    # Errors of 1 rad and of 100%, in ns: 10 MHz has a period of 100 ns.
    assert one.tau_err[0] == pytest.approx(100 / (2 * np.pi) * np.hypot(1, one.phase[0]))


def test_curve_fit_finds_the_phases_of_three_sine_waves(write_file):
    one = rawice.raw_acq(write_file("sine.h5", [10])).check_input([0, 0, 0])
    x = np.arange(1, 129)
    phases = [3.9, 4.0, 4.1]
    one.time_streams = np.array([rawice.objective(x, 20.0, 1.0, phase, 0.0) for phase in phases])

    one.get_curve_fit()

    np.testing.assert_allclose(one.phase, phases, atol=1e-6)
    np.testing.assert_allclose(one.phase_unwrapped, [0, 0.1, 0.2], atol=1e-6)


def test_curve_fit_plots_have_one_point_for_each_frame(write_file):
    one = rawice.raw_acq(write_file("plot.h5", [10])).check_input([0, 0, 0])
    one.time_streams = np.ones((3, 8))
    one.amp = [2.0] * 3
    one.freq_stability = [1.0] * 3
    one.phase = [1.0] * 3
    one.vert = [0.0] * 3
    one.tau_shift = [0.0, 0.1, 0.2]
    one.tau_err = [0.1] * 3

    one.get_single_curve_fit(0)


# Measuring a clock


@pytest.fixture
def made_up_delays(monkeypatch):
    def inspect(one):
        one.tau = np.array([2.0])
        one.angles = np.array([0.1])

    monkeypatch.setattr(rawice.raw_acq._CheckInput, "inspect_maser", inspect)


def test_clock_skips_an_unreadable_file(made_up_delays, tmp_path, write_file):
    write_file("1.h5", [10])
    (tmp_path / "2.h5").write_text("not HDF5")

    with pytest.warns(UserWarning, match="Skipping unreadable"):
        clock = rawice.analyse_maser(tmp_path, [0, 0, 0])

    assert len(clock.fpgatime) == 1


def test_clock_needs_one_readable_file(made_up_delays, tmp_path, write_file):
    rawice.raw_acq(write_file("previous.h5", [50]))
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "1.h5").write_text("not HDF5")

    with pytest.warns(UserWarning, match="Skipping unreadable"):
        with pytest.raises(OSError, match="No readable acquisition files"):
            rawice.analyse_maser(folder, [0, 0, 0])


@pytest.mark.parametrize("step", [1.0, 0.1])
def test_allan_deviation_of_a_known_clock(step):
    """A clock whose rate wanders by white noise has a known Allan deviation.

    The board had been running for a day before the first snapshot.
    """
    pytest.importorskip("allantools")
    noise = 1e-10
    rates = np.random.default_rng(1).normal(0, noise, 20000)
    clock = object.__new__(rawice.analyse_maser)
    clock.fpgatime = (86400 + np.arange(rates.size) * step) / 2.56e-6
    clock.taus = np.cumsum(rates) * step / 1e-9

    clock.get_allan_deviation()

    assert clock.adev_taus[0] == pytest.approx(step)
    nearest = np.argmin(np.abs(clock.adev_taus - 20 * step))
    expected = noise / np.sqrt(clock.adev_taus[nearest] / step)
    assert clock.adevs[nearest] == pytest.approx(expected, rel=0.1)


def test_allan_deviation_warns_about_gaps():
    pytest.importorskip("allantools")
    clock = object.__new__(rawice.analyse_maser)
    clock.fpgatime = np.r_[np.arange(500), np.arange(600, 1000)] / 2.56e-6
    clock.taus = np.random.default_rng(1).normal(0, 1, 900)

    with pytest.warns(UserWarning, match="1 of 899 snapshots"):
        clock.get_allan_deviation()


# Finding files


def test_newest_files_come_from_a_folder_or_a_pattern(tmp_path):
    folder = tmp_path / "run" / "raw_acq"
    folder.mkdir(parents=True)
    # From oldest to newest. The names are not in this order, and two have no ending.
    oldest, first, second = folder / "old", folder / "adc", folder / "2.h5"
    for age, path in enumerate([oldest, first, second, folder / "3.lock"], start=1):
        path.write_text("data")
        os.utime(path, (age, age))
    (folder / "4.h5").mkdir()

    for path in (folder, f"{folder}/", folder / "*", tmp_path / "*" / "raw_acq" / "*"):
        assert rawice.get_newest_file(path) == str(second)
        assert rawice.get_second_newest_file(path) == str(first)


def test_the_beginning_of_a_file_name_is_enough(tmp_path):
    for age, name in enumerate(["000001", "000002", "100000"], start=1):
        (tmp_path / name).write_text("data")
        os.utime(tmp_path / name, (age, age))

    assert rawice.get_newest_file(tmp_path / "0000") == str(tmp_path / "000002")
    assert rawice.get_newest_file(tmp_path / "000001") == str(tmp_path / "000001")


def test_a_folder_without_data_gives_a_clear_error(tmp_path):
    (tmp_path / "1.lock").write_text("locked")

    with pytest.raises(FileNotFoundError):
        rawice.get_newest_file(tmp_path)
    with pytest.raises(FileNotFoundError):
        rawice.get_second_newest_file(tmp_path)
    with pytest.raises(FileNotFoundError):
        rawice.analyse_maser(tmp_path, [0, 0, 0])


def test_progressbar_of_nothing():
    assert list(rawice.progressbar([], out=io.StringIO())) == []
