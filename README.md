# rawice

Read the raw data that ICE boards record, check their inputs, and measure how steady a clock is.

ICE boards are the electronics that digitize the antenna signals at CHIME and at its outrigger telescopes.
From time to time a board saves a snapshot: 2048 samples in a row from one input, before any processing. The snapshots are stored in HDF5 files, usually in a folder named `raw_acq`.

## Install

You need Python 3.12 or newer.

```sh
git clone https://github.com/WVURAIL/rawice.git
cd rawice
python -m pip install -e .
```

After that, `import rawice` works from any folder. To use the notebooks too, run `python -m pip install -r requirements-notebooks.txt`.

## Check an input

An input is written as `[crate, slot, input]`, with inputs from 0 to 15.

```python
import matplotlib.pyplot as plt
import rawice

data = rawice.raw_acq("raw_acq/000000")
one = data.check_input([0, 0, 12])
one.plot_single_input_diagnostics()
plt.show()
```

`one.time_streams` holds the snapshots of that input, one in each row.

## Measure a clock

Connect the clock's 10 MHz output to an input. The board samples it with its own clock, so the measured delay shows how the two drift apart.

```python
clock = rawice.analyse_maser("raw_acq/", [0, 0, 12])
clock.plot_delays()
clock.get_allan_deviation()
plt.show()
```

`clock.taus` holds the delays in nanoseconds. `get_allan_deviation` needs `allantools`, which is in `requirements-notebooks.txt`.

## What is here

| File | What it does |
| --- | --- |
| [rawice.py](rawice.py) | The functions above |
| [raw_acq_diagnostics](raw_acq_diagnostics/) | A command-line tool that plots the spectrum over time, summed over the inputs, of data from the Green Bank outrigger |
| [notebooks](notebooks/) | Clock tests and input checks |
| [tests](tests/) | Tests that run without a board |

For the command-line tool:

```sh
python -m pip install -r requirements-diagnostics.txt
python raw_acq_diagnostics/raw_acq_cli.py plot-summed-spectrum --raw-acq-dir /path/to/raw_acq
```

It plots the last 24 hours. Add `--help` to see how to choose the time. Without `--raw-acq-dir`, it looks in the folder on the computer at Green Bank.

## Notebooks

The notebooks keep the plots they were saved with. The data they read is not in this repository.

| Notebook | What it shows |
| --- | --- |
| [clock-test-2022-06-13](notebooks/clock-test-2022-06-13.ipynb) | The TM-4 and TM5101 clocks over 66 hours, a check of one input, and a histogram of each of the 16 inputs |
| [clock-test-2022-07-12-1000fps](notebooks/clock-test-2022-07-12-1000fps.ipynb) | The same two clocks and the CHIME clock over 14 hours, compared with each other |
| [clock-test-2022-07-14-2000fps](notebooks/clock-test-2022-07-14-2000fps.ipynb) | The same comparison, in a second test of 14 hours |
| [clock-test-2022-07-20-curve-fit](notebooks/clock-test-2022-07-20-curve-fit.ipynb) | Four clocks, measured by fitting a sine wave to each snapshot |
| [gbo-clock-stability](notebooks/gbo-clock-stability.ipynb) | Delays and Allan deviation of the maser at Green Bank over 72 hours |

The numbers before `fps` come from the names of the data folders. The plots saved in those two notebooks have about one snapshot a second.

When you look at the saved plots:

- Some jumps in the delay plots of 13 June and of the maser are not jumps of the clock. For example, the code of that time did not join the delays of one data file to the next.
- The Allan deviation plots assume one snapshot a second. That is about right for 12 and 14 July. The snapshots of 13 June and of the maser are further apart, so those plots have the wrong scale.
- The Allan deviation plots start at about 40 to 50 s, because the code of that time took the averaging times from the board's own counter. Shorter averaging times, down to the time between two snapshots, are missing.
- The error bars of 20 July are 20% too small. They are in samples of 1.25 ns, not in nanoseconds.

If you run the notebooks again:

- Put the data folder next to the notebook, or change the path in its second or third cell. `gbo-clock-stability` has another path in its last cell with code.
- The notebooks of 12 and 14 July were written when `taus` was in seconds. It has been in nanoseconds since December 2022, so remove each `/1e-9`, and multiply the delays that go into `allan.oadev` by `1e-9`. Also add `import allantools as allan` to the first cell, and write `taus = "all"` in the calls of `allan.oadev`.

If you have older plots or code of your own:

- Make the plots from `get_allan_deviation` again. From December 2022 until the correction of December 2026, its values were a billion times too large. The Allan deviation plots saved in these notebooks were made before August 2022, so they don't have that error. Before the correction it also assumed one snapshot a second, so plots made at any other rate have the wrong scale.
- An input is now `[crate, slot, input]`, as the instructions always said. Before, the code read it as `[slot, crate, input]`.
- Keep the file that you open: `acq = raw_acq(file)`, then `acq.check_input([0, 0, 12])`. `raw_acq.check_input(...)` without a file no longer works. It used the file that was opened last, whichever that was.

## Who made it

- Pranav Sanghavi started `rawice.py` and made the notebook about the maser at Green Bank.
- Audrey Zinn extended `rawice.py` and made the clock tests in 2022.
- Bridget Andersen wrote `raw_acq_diagnostics`.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```
