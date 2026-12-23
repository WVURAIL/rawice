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
| [raw_acq_diagnostics](raw_acq_diagnostics/) | A command-line tool that plots the spectra of CHIME and outrigger inputs over time |
| [notebooks](notebooks/) | Clock tests and input checks |
| [tests](tests/) | Tests that run without a board |

For the command-line tool:

```sh
python -m pip install -r requirements-diagnostics.txt
python raw_acq_diagnostics/raw_acq_cli.py --help
```

## Notebooks

The notebooks keep the plots they were saved with. The data they read is not in this repository.

| Notebook | What it shows | Old name |
| --- | --- | --- |
| [clock-test-2022-06-13](notebooks/clock-test-2022-06-13.ipynb) | A first look at the TM-4 and TM5101 clocks | 6.13.22 ICE Board Clock Analysis |
| [clock-test-2022-06-24-500fps](notebooks/clock-test-2022-06-24-500fps.ipynb) | The same two clocks, with 500 snapshots a second | 6.24 500 fps |
| [clock-test-2022-06-24-1000fps](notebooks/clock-test-2022-06-24-1000fps.ipynb) | 1000 snapshots a second | 6.24 1000 fps |
| [clock-test-2022-06-24-2000fps](notebooks/clock-test-2022-06-24-2000fps.ipynb) | 2000 snapshots a second | 6.24 2000 fps |
| [clock-test-2022-07-12-1000fps](notebooks/clock-test-2022-07-12-1000fps.ipynb) | Both clocks and the CHIME clock, compared with each other | 7.12 1000 fps |
| [clock-test-2022-07-14-2000fps](notebooks/clock-test-2022-07-14-2000fps.ipynb) | The same comparison, with 2000 snapshots a second | 7.14 2000 fps |
| [clock-test-2022-07-20-curve-fit](notebooks/clock-test-2022-07-20-curve-fit.ipynb) | Four clocks, measured by fitting a sine wave to each snapshot | Automation test |
| [gbo-clock-stability](notebooks/gbo-clock-stability.ipynb) | Delays and Allan deviation of the maser at Green Bank | GPS-Clock-Characterization |
| [gbo-input-check](notebooks/gbo-input-check.ipynb) | The level, spectrum and histogram of each input at Green Bank | analyse_raw_adc |

If you run them again:

- Put the data folder next to the notebook, or change the path in its second or third cell.
- The three notebooks that compare clocks (24 June at 2000, 12 July and 14 July) were written when `taus` was in seconds. It has been in nanoseconds since December 2022, so remove the `/1e-9`.
- Between December 2022 and December 2026, `get_allan_deviation` gave values a billion times too large. Plots made with it in that time need to be made again. The ones saved in these notebooks are from June and July 2022, so they don't have that error.
- Until December 2026 it also assumed one snapshot a second. The 24 June test at 2000 took about 2000 a second, so the two Allan deviation plots in that notebook have the wrong scale.

## Who made it

- Pranav Sanghavi started `rawice.py` and made the two Green Bank notebooks.
- Audrey Zinn extended `rawice.py` and made the clock tests in 2022.
- Bridget Andersen wrote `raw_acq_diagnostics`.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```
