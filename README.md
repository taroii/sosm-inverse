# Parameter Inference for the Stokes-Onsager-Stefan-Maxwell Equations: A Finite Element Approach

This repository contains the code for the paper *Parameter Inference for the Stokes-Onsager-Stefan-Maxwell Equations: A Finite Element Approach*.

## I. Overview

The Stokes-Onsager-Stefan-Maxwell (SOSM) equations model flow and cross-diffusion in concentrated mixtures. We infer the Stefan-Maxwell diffusivities from sparse, noisy measurements, using a high-order finite element discretization of the SOSM equations as the forward model. The code implements the two methods of the paper:

1. **Direct adjoint optimization** fits the diffusivities through the full nonlinear model, with the gradient computed by the adjoint method.

2. **The outer Picard iteration** alternates a parameter fit with the concentrations held fixed and a nonlinear forward solve that updates them.

It reproduces the paper's experiments on a non-ideal binary mixture: the recovery of the diffusivity by direct optimization, the convergence criterion for the outer iteration and its comparison with the observed rate, and the comparison of the two methods in accuracy and cost.

## II. Getting Started

The forward model is built on [Firedrake](https://www.firedrakeproject.org) (Python 3.10 or
greater), which compiles its own PETSc and so is not installable from a
`requirements.txt`. Follow Firedrake's
[install instructions](https://www.firedrakeproject.org/install.html), which install the
system packages, build PETSc, and then install Firedrake into a virtual environment:

```bash
curl -O https://raw.githubusercontent.com/firedrakeproject/firedrake/main/scripts/firedrake-configure
sudo apt install $(python3 firedrake-configure --show-system-packages)
# ... build PETSc, per the link above ...
python3 -m venv venv-firedrake
. venv-firedrake/bin/activate
export $(python3 firedrake-configure --show-env)
pip install --no-binary h5py 'firedrake[check,netgen]'
pip install matplotlib tabulate
```

Verify the install before running anything, in particular that MPI is not duplicated:

```bash
firedrake-check
mpiexec -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.rank)"
```

The second command should print `0` and `1`. Two zeros means two MPI stacks are linked into
the same process, and every subsequent "parallel" run will silently be serial.

### Activating the environment

Once installed, each new shell needs the environment activated. The simplest way is

```bash
source scripts/env.sh
```

which activates Firedrake and applies the run settings used for the reported experiments.

To activate manually instead:

```bash
conda deactivate                              # only if a conda env is active
. venv-firedrake/bin/activate
export $(python3 firedrake-configure --show-env)
```

If you have conda installed in your system, do not skip the `conda deactivate` step. An active conda environment puts its `lib/` ahead of the system MPI and HDF5 that PETSc was compiled against. The `export` sets `PETSC_DIR` and
`PETSC_ARCH`, which Firedrake needs to find PETSc when it compiles kernels at run time.

### Lean 

We formalized our results in Lean. To install Lean, run:

```
brew install elan-init
```

and download the current stable version of Lean:

```
elan default stable
```

Refer to the README in `lean/` for more details. 

## III. Reproducing the Results

Three scripts cover the whole workflow:

```bash
source scripts/env.sh          # activate Firedrake and set the run settings
bash scripts/check.sh          # print versions, run one small forward solve, list the runs present
bash scripts/run_all.sh all    # run every experiment, then write the tables and figures
```

We've organized `run_all.sh` to be able to be run in stages, so that you can customize which results to reproduce. Note that some stages require other stages to have been run on that machine as prerequisites. 

| Stage | Result |
|---|---|
| (no stage) | Lists the stages and the converged runs already present |
| `all` | Every stage below, in the order listed |
| `convergence` | Reproduction of the reference convergence table in two and three dimensions |
| `noise` | Direct optimization against the noise level |
| `mesh` | Direct optimization against the inversion mesh |
| `start` | Direct optimization from six further starting guesses |
| `operating` | Direct optimization at three further true diffusivities |
| `criterion` | The three-solve convergence criterion across meshes, sensors, fields, and operating points |
| `paired` | The outer Picard iteration and direct optimization on the same noise seeds |
| `offset` | Predicted against observed offset of the Picard fixed point (needs `paired`) |
| `tables` | Every number reported in the paper, written to `tables.log` |
| `figures` | The four figures, written as PDF to `figures/` |

Examples:

```bash
bash scripts/run_all.sh                  # list the stages and the runs already present
bash scripts/run_all.sh noise mesh       # run the two stages
bash scripts/run_all.sh tables figures   # recompute tables and figures from the runs present
```

The solver stages runs sequentially and can take several hours in total. They refuse to start from
a git tree with uncommitted changes, because every run records the commit it came from. Each
run writes its own directory under `runs/`, and the tables and figures always use the newest
converged run of each configuration. A stage warns when a stage it depends on has not been run.

## IV. System Specifications for Reported Runs

For all of the experiments and results we report in our paper, we use a dedicated Linux server with the following specifications:

| **Component** | **Details** |
|--------------|-------------|
| **Machine**  | Lenovo ThinkStation P3 Tower Gen 2 |
| **CPU**      | Intel Core Ultra 9 285K (24 cores, up to 7.3 GHz) |
| **GPU**      | NVIDIA RTX 4000 Ada Generation (Lovelace) |
| **RAM**      | 48 GB |
| **Storage**  | 1.86 TB NVMe SSD + 2×10.9 TB HDD (≈ 23.7 TB total) |
| **OS**       | Ubuntu 24.04.2 LTS (Noble Numbat) |
| **Driver**   | NVIDIA 580.126.09 |

## V. References

Our forward model is adapted from the following works of Baier-Reinio and coauthors,
whose implementations we've referenced when designing ours. These references include the SOSM
discretization we invert (`doi:10.1137/25M1734385`) and the constraint formulation
we use to make the residual differentiable (`arXiv:2510.14923`).

```bibtex
@article{baier2026high,
  title   = {High-Order Finite Element Methods for Three-Dimensional
             Multicomponent Convection-Diffusion},
  author  = {Baier-Reinio, Aaron and Farrell, Patrick E.},
  journal = {SIAM Journal on Scientific Computing},
  volume  = {48},
  number  = {2},
  pages   = {A540--A567},
  year    = {2026},
  doi     = {10.1137/25M1734385}
}

@article{baier2025electroneutral,
  title   = {Finite element methods for electroneutral multicomponent
             electrolyte flows},
  author  = {Baier-Reinio, Aaron and Farrell, Patrick E. and Monroe, Charles W.},
  journal = {arXiv preprint arXiv:2510.14923},
  year    = {2025}
}
```

Archived software versions for the first paper are on Zenodo at
[`10.5281/zenodo.16416180`](https://doi.org/10.5281/zenodo.16416180); code and data for
its reported results are at <https://zenodo.org/records/16416181>.
