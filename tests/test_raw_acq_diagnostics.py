"""Tests of the command-line tool in raw_acq_diagnostics, with small made-up files."""

import ast
import datetime
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

from click.testing import CliRunner
import h5py
import numpy as np
import pytest

from conftest import START
from raw_acq_diagnostics import raw_acq_cli as cli
from raw_acq_diagnostics import raw_acq_diagnostics as diagnostics

ROOT = Path(__file__).resolve().parents[1]
UTC = datetime.timezone.utc
HOUR = 3600
DAY = 24 * HOUR


def utc(ctime):
    return datetime.datetime.fromtimestamp(ctime, tz=UTC)


@pytest.fixture
def any_timezone(monkeypatch):
    """Some computers have no "US/Eastern", so use UTC for every name."""
    monkeypatch.setattr(diagnostics.pytz, "timezone", lambda name: diagnostics.pytz.utc)


@pytest.fixture
def load_files(tmp_path):
    def load(paths, folder=tmp_path):
        names = np.array([str(path) for path in paths])
        return diagnostics.RawAcq(filenames=names, plot_dir=str(tmp_path), raw_acq_dir=str(folder))

    return load


@pytest.fixture
def load_dates(tmp_path):
    def load(start, end):
        dates = np.array([utc(start), utc(end)])
        return diagnostics.RawAcq(dates=dates, plot_dir=str(tmp_path), raw_acq_dir=str(tmp_path))

    return load


@pytest.fixture
def run(tmp_path):
    """The name of a folder like the ones that a telescope makes for each run."""
    name = "2022-10-01T00:00:00Z_gbo_rawadc"
    (tmp_path / name).mkdir()
    return name


# Reading files by name


def test_files_by_name_give_all_frames_in_utc(load_files, write_file):
    paths = [
        write_file("first.h5", [10, 11]),
        write_file("second.h5", [20, 21], times=START + HOUR + np.arange(2)),
    ]
    data = load_files(paths)

    np.testing.assert_array_equal(data.timestream[:, 0], [10, 11, 20, 21])
    assert data.start_time.isoformat() == "2022-10-01T16:00:00+00:00"
    assert data.end_time.isoformat() == "2022-10-01T17:00:01+00:00"


def test_frames_are_counted_when_the_counter_starts_again(load_files, write_file):
    paths = [
        write_file("first.h5", [10] * 4, counts=[200, 200, 300, 300],
                   times=START + np.array([0, 0, 30, 30])),
        write_file("second.h5", [10] * 4, counts=[100, 100, 200, 200],
                   times=START + np.array([60, 60, 90, 90])),
    ]
    data = load_files(paths)

    assert data.num_frames == 4
    np.testing.assert_array_equal(data.ctime_frames, START + np.array([0, 30, 60, 90]))


def test_an_unreadable_file_is_skipped(load_files, tmp_path, write_file):
    bad = tmp_path / "first.h5"
    bad.write_text("not HDF5")
    os.utime(bad, (START - 1, START - 1))

    data = load_files([bad, write_file("second.h5", [10])])

    np.testing.assert_array_equal(data.timestream[:, 0], [10])


def test_only_unreadable_files_give_an_error(load_files, tmp_path):
    paths = [tmp_path / "bad1.h5", tmp_path / "bad2.h5"]
    for path in paths:
        path.write_text("not HDF5")

    with pytest.raises(diagnostics.RawAcqException):
        load_files(paths)


def test_no_file_names_give_an_error(load_files):
    with pytest.raises(diagnostics.RawAcqException):
        load_files([])


def test_files_by_name_do_not_need_the_data_folder(load_files, tmp_path, write_file):
    data = load_files([write_file("one.h5", [10])], folder=tmp_path / "missing")

    assert len(data.timestream) == 1


# Reading files by date


@pytest.mark.parametrize("index, expected", [(0, [0, 1]), (1, [0, 1, 2]), (2, [1, 2])])
def test_dates_open_the_file_and_its_neighbours(monkeypatch, load_dates, run, write_file, index, expected):
    for number in range(3):
        times = START + HOUR * number + np.arange(2)
        write_file(f"{run}/{number}.h5", [10 + number] * 2, times=times)
    opened = []
    original = h5py.File

    def open_file(path, *args, **kwargs):
        opened.append(Path(path).name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(diagnostics.h5py, "File", open_file)
    data = load_dates(START + HOUR * index - 1, START + HOUR * index + 2)

    assert opened == [f"{number}.h5" for number in expected]
    np.testing.assert_array_equal(data.timestream[:, 0], [10 + index] * 2)


def test_dates_with_one_file_are_utc(load_dates, run, write_file):
    write_file(f"{run}/only.h5", [10, 11])
    data = load_dates(START - 1, START + 2)

    np.testing.assert_array_equal(data.timestream[:, 0], [10, 11])
    np.testing.assert_array_equal(data.ctimes, [START, START + 1])
    assert data.start_time.isoformat() == "2022-10-01T16:00:00+00:00"
    assert data.end_time.isoformat() == "2022-10-01T16:00:01+00:00"


def test_dates_without_a_run_give_an_error(load_dates):
    with pytest.raises(diagnostics.RawAcqException):
        load_dates(START - 1, START + 2)


def test_a_run_without_files_gives_an_error(load_dates, run):
    with pytest.raises(diagnostics.RawAcqException):
        load_dates(START - 1, START + 2)


def test_dates_far_from_every_file_give_an_error(load_dates, run, write_file):
    write_file(f"{run}/old.h5", [10, 11])

    with pytest.raises(diagnostics.RawAcqException):
        load_dates(START + DAY, START + DAY + 2)


def test_dates_without_frames_give_an_error(load_dates, run, write_file):
    path = write_file(f"{run}/old-frames.h5", [10, 11], times=START - DAY + np.arange(2))
    os.utime(path, (START, START))

    with pytest.raises(diagnostics.RawAcqException, match="No acquisition frames overlap"):
        load_dates(START - 1, START + 2)


# Plots


@pytest.mark.parametrize("name", ["ctimes_all_averaged", "ctimes_dates"])
def test_plot_times_are_utc(name):
    tree = ast.parse((ROOT / "raw_acq_diagnostics/raw_acq_diagnostics.py").read_text())
    line = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    )
    names = dict(np=np, datetime=datetime, pytz=diagnostics.pytz,
                 ctimes_all=np.array([[START]]), ctimes=np.array([START]))
    exec(compile(ast.Module(body=[line], type_ignores=[]), name, "exec"), names)

    assert names[name][0].isoformat() == "2022-10-01T16:00:00+00:00"


@pytest.mark.parametrize("bad_inputs", [[[0, 0, 0]], [], diagnostics.BAD_INPUTS],
                         ids=["one", "none", "the usual list"])
def test_summed_spectrum_leaves_out_bad_inputs(any_timezone, bad_inputs):
    data = object.__new__(diagnostics.RawAcq)
    data.start_time, data.end_time = utc(START), utc(START + 30)
    data.plot_dir = "."
    read = []

    def calc_fft(*selected):
        read.append(selected)
        return np.ones((2, 1024)), np.ones(1024)

    data.calc_fft = calc_fft
    data.get_timestream_for_input = lambda *selected: (
        np.ones((2, 2048)), np.array([START, START + 30]), np.array([100, 200]))

    data.plot_total_dynamic_spectrum(
        mask_rfi=False, mask_sun=False, ds_time_factor=1, ds_freq_factor=1,
        save_plot=False, bad_inputs=bad_inputs,
    )

    bad = {tuple(selected) for selected in bad_inputs}
    assert len(read) == 256 - len(bad)
    assert bad.isdisjoint(read)


def test_summed_spectrum_needs_one_good_input():
    data = object.__new__(diagnostics.RawAcq)
    data.calc_fft = mock.Mock(side_effect=AssertionError("a bad input was read"))
    every_input = [[0, slot, number] for slot in range(16) for number in range(16)]

    with pytest.raises(diagnostics.RawAcqException):
        data.plot_total_dynamic_spectrum(bad_inputs=every_input)
    data.calc_fft.assert_not_called()


def test_plots_are_saved_under_the_given_name(monkeypatch, tmp_path):
    pdf = mock.MagicMock()
    monkeypatch.setattr(diagnostics, "PdfPages", pdf)
    data = object.__new__(diagnostics.RawAcq)
    data.plot_dir = str(tmp_path)
    data.num_inputs = 0
    data.start_time = data.end_time = utc(START)

    data.plot_input_summary_diagnostic(
        inputs=np.empty((0, 3), dtype=int), plot_types=[], plot_filename="summary")
    assert pdf.call_args.args[0] == str(tmp_path / "summary.pdf")
    data.plot_slot_dynamic_spectrum_summary(0, 0, plot_filename="slot")
    assert pdf.call_args.args[0] == str(tmp_path / "slot.pdf")


def test_downsample_averages_time_then_frequency_blocks():
    data = object.__new__(diagnostics.RawAcq)
    intensity = np.arange(35, dtype=float).reshape(7, 5)
    intensity[0, 0] = np.nan

    result = data.downsample(intensity, time_factor=3, freq_factor=2)

    # The leftover row and column are dropped; NaN is skipped in the means.
    np.testing.assert_allclose(result, [[6.75, 7.5], [20.5, 22.5]])


@pytest.mark.filterwarnings("ignore:no explicit representation of timezones")
@pytest.mark.parametrize("bad_inputs, plot_filename", [
    ([[0, 0, 0]], "maintenance"),
    ([], "maintenance"),
    ([[0, 0, 0]], None),
])
def test_maintenance_plot_leaves_out_bad_inputs(any_timezone, monkeypatch, tmp_path, bad_inputs, plot_filename):
    read = []

    def get_timestream_for_input(*selected):
        read.append(selected)
        return np.ones((1, 8)), np.array([START]), np.array([100])

    data = types.SimpleNamespace(get_timestream_for_input=get_timestream_for_input)
    pdf = mock.MagicMock()
    monkeypatch.setattr(diagnostics, "RawAcq", lambda **kwargs: data)
    monkeypatch.setattr(diagnostics, "identify_gbo_maintenance_days", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(diagnostics, "PdfPages", pdf)
    name = {} if plot_filename is None else {"plot_filename": plot_filename}

    diagnostics.plot_maintenance_vs_nonmaintenance_timeseries(
        "2024-01-01 00:00:00", "2024-01-02 00:00:00", plot_types=[],
        bad_inputs=bad_inputs, plot_dir=str(tmp_path), **name)

    assert len(read) == 256 - len(bad_inputs)
    assert ((0, 0, 0) in read) == (not bad_inputs)
    if plot_filename:
        assert pdf.call_args.args[0] == str(tmp_path / "maintenance.pdf")


def test_main_plots_the_16_slots_of_crate_0(any_timezone, monkeypatch, tmp_path):
    data = mock.Mock()
    monkeypatch.setenv("RAW_ACQ_DIR", str(tmp_path))
    monkeypatch.setattr(diagnostics, "RawAcq", mock.Mock(return_value=data))

    diagnostics.main()

    calls = data.plot_slot_dynamic_spectrum_summary.call_args_list
    assert [call.args for call in calls] == [(0, slot) for slot in range(16)]


# The command line


def summed_spectrum(folder, email=()):
    cli.plot_summed_spectrum.callback(
        start_time="", end_time="", mask_rfi=False, mask_sun=False,
        ds_time_factor=3, ds_freq_factor=1, site="gbo", save_plot=True,
        raw_acq_dir=str(folder), plot_dir=str(folder), email=email,
    )


@pytest.mark.parametrize("command", [
    ["-c", "from raw_acq_diagnostics import raw_acq_cli; assert callable(raw_acq_cli.rad.RawAcq)"],
    ["raw_acq_diagnostics/raw_acq_cli.py", "--help"],
], ids=["import", "file"])
def test_command_line_tool_starts(command):
    result = subprocess.run([sys.executable, "-B", *command], cwd=ROOT, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dates, message", [
    (["--start-time", "2024-01-01 00:00:00"], "provide both"),
    (["--end-time", "2024-01-01 00:00:00"], "provide both"),
    (["--start-time", "invalid", "--end-time", "invalid"], "times must use"),
], ids=["no end", "no start", "invalid"])
def test_wrong_dates_give_an_error(any_timezone, monkeypatch, tmp_path, dates, message):
    load = mock.Mock()
    monkeypatch.setattr(cli.rad, "RawAcq", load)

    result = CliRunner().invoke(cli.cli, ["plot-summed-spectrum", "--raw-acq-dir", str(tmp_path), *dates])

    assert result.exit_code == 2, result.output
    assert message in result.output
    load.assert_not_called()


def test_the_default_folder_is_the_one_at_green_bank():
    result = CliRunner().invoke(cli.cli, ["plot-summed-spectrum"], env={"RAW_ACQ_DIR": None})

    assert result.exit_code == 2
    assert "'/home/masuilab/data/raw_acq/' does not exist" in result.output


def test_without_dates_the_plot_covers_the_last_24_hours(any_timezone, monkeypatch, tmp_path):
    load = mock.Mock(return_value=mock.Mock(plot_dir=str(tmp_path)))
    monkeypatch.setattr(cli.rad, "RawAcq", load)
    load.return_value.start_time = load.return_value.end_time = utc(START)

    before = datetime.datetime.now(tz=UTC)
    summed_spectrum(tmp_path)
    after = datetime.datetime.now(tz=UTC)

    start, end = load.call_args.kwargs["dates"]
    assert load.call_args.kwargs["raw_acq_dir"] == str(tmp_path)
    assert before <= end + datetime.timedelta(minutes=5) <= after
    assert end - start == datetime.timedelta(hours=24)


@pytest.mark.parametrize("username, password", [(None, "example"), ("example", None)])
def test_email_needs_a_name_and_a_password(any_timezone, monkeypatch, tmp_path, username, password):
    data = mock.Mock(plot_dir=str(tmp_path), start_time=utc(START), end_time=utc(START))
    send = mock.Mock()
    monkeypatch.setattr(cli.rad, "RawAcq", mock.Mock(return_value=data))
    monkeypatch.setattr(cli, "username", username)
    monkeypatch.setattr(cli, "app_password", password)
    monkeypatch.setattr(cli, "send_email", send)

    summed_spectrum(tmp_path, email=("recipient@example.invalid",))

    send.assert_not_called()
