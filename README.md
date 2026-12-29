pyGSM
==============================
[//]: # (Badges)
[![GitHub Actions Build Status](https://github.com/ZimmermanGroup/pyGSM/workflows/CI/badge.svg)](https://github.com/ZimmermanGroup/pyGSM/actions?query=workflow%3ACI)
[![codecov](https://codecov.io/gh/ZimmermanGroup/pyGSM/branch/master/graph/badge.svg)](https://codecov.io/gh/ZimmermanGroup/pyGSM/branch/master)


Reaction path and photochemistry tool


## Documentation
See https://zimmermangroup.github.io/pyGSM/

The hosted documentation was last built in March 2021 and does not cover installation or the current backends. For installing and a first run, use this README.


## Install instructions
pyGSM can be installed by setting up a python environment (e.g. venv, conda), cloning the GitHub repository, and installing with pip. From the root directory in the git repository, this would look like:
```
pip install -e .
```
pyGSM is not on PyPI (the `pygsm` package there is unrelated). To install without cloning, point pip at this repository:
```
pip install "pyGSM @ git+https://github.com/ZimmermanGroup/pyGSM.git"
```

### Electronic structure backends
The commands above install pyGSM without an electronic structure package. Q-Chem, ORCA, Molpro, TeraChem, BAGEL and the others listed under `gsm -h` are external programs that you install separately. Two GFN-xTB backends can be installed with pip as optional extras:

| Extra | `-package` | Notes |
|---|---|---|
| `pyGSM[tblite]` | `tblite_lot` | Recommended. Uses [tblite](https://github.com/tblite/tblite), which has wheels for Python 3.10 to 3.14. |
| `pyGSM[xtb]` | `xTB_lot` | Uses xtb-python, which has had no release since 2022 and has wheels only up to Python 3.11. |

For example:
```
pip install -e ".[tblite]"
```

### pixi
With [pixi](https://pixi.sh), `pixi install` creates an environment with pyGSM and the tblite backend, and `pixi run -e test test` runs the tests.

## Getting started
This example finds the transition state of the Diels-Alder reaction between butadiene and ethylene with the double-ended growing string method and GFN2-xTB. It needs the `tblite` extra (see the install instructions above) and takes about three minutes on four cores.

`pyGSM/data/diels_alder.xyz` holds the reactant and the product as two frames with the atoms in the same order. GSM writes its output into the current directory, so run it in a directory of its own:
```
mkdir diels_alder_run
cd diels_alder_run
cp ../pyGSM/data/diels_alder.xyz .
gsm -mode DE_GSM -xyzfile diels_alder.xyz -package tblite_lot -ID 0 > gsm.log 2>&1
```
The end of `gsm.log` reports the result. `TS energy` (the barrier) and `Delta E` (the reaction energy) are in kcal/mol relative to the reactant:
```
 TS energy: 8.4032
 absolute energy TS node -11175.5213
 min reactant node: 0 min product node 10 TS node is 5
 Delta E is -68.2147
```
With several threads the TS energy can differ by a few tenths of a kcal/mol from run to run (8.40 to 8.61 in our runs); with `OMP_NUM_THREADS=1` the run is reproducible. The main output files are:

| File | Contents |
|---|---|
| `opt_converged_000.xyz` | the optimized string in Molden format, one frame per node, with energies |
| `TSnode_0.xyz` | the transition state geometry |
| `0000_string.png` | plot of the energy along the string |

GSM prints errors raised during the string optimization and carries on, so check `gsm.log` for `Traceback` before trusting a result.
