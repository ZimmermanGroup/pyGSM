pyGSM
==============================
[//]: # (Badges)
[![GitHub Actions Build Status](https://github.com/ZimmermanGroup/pyGSM/workflows/CI/badge.svg)](https://github.com/ZimmermanGroup/pyGSM/actions?query=workflow%3ACI)
[![codecov](https://codecov.io/gh/ZimmermanGroup/pyGSM/branch/master/graph/badge.svg)](https://codecov.io/gh/ZimmermanGroup/pyGSM/branch/master)


Reaction path and photochemistry tool


## Documentation
See https://zimmermangroup.github.io/pyGSM/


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
