# Chapter 5: Reduced order modeling and inverse state estimation

**Authors:** Olga Mula and Agustín Somacal

This folder accompanies the chapter on reduced order modeling of parametric
PDEs and applications to inverse state estimation.

## 🧭 Guide into the code

Two main notebooks (found in `chapters/05-reduced-order-modeling/src/notebooks/`) gather all the experiments:

- `LinearRom.ipynb`
- `NonLinearRom.ipynb`

In `LinearRom.ipynb` you will find numerical experiments to help understand linear reduced order modeling using
the diffusion equation as guiding example. There you will find:

1. The problem setting.
2. Different strategies of how to build a reduced basis (RB).
3. How to accelerate the solution of the forward problem using RB.
4. To explore how the Riesz representers look like.
5. How to implement PBDW.
6. How to solve inverse problems with RB and PBDW.

In `NonLinearRom.ipynb` you will find numerical experiments to understand the need and the effect of using non-linear
spaces to approximate a given manifold. In this case the guiding example is the step function.

To run the notebooks you can navigate from the terminal using
`cd chapters/05-reduced-order-modeling/src/notebooks/` and after activating the environment (see below *"Setting up environments"*) running

```bash
jupyter-lab LinearRom.ipynb
```

or

```bash
jupyter-lab NonLinearRom.ipynb
```

## 📊 Figures

Run scripts in `src/MakeFigures/` to generate chapter figures. From the repo main folder (after activating environment)
run in the terminal:

- `python chapters/05-reduced-order-modeling/src/MakeFigures/diffusion_convergence_rates.py`
- `python chapters/05-reduced-order-modeling/src/MakeFigures/example_of_diffusion.py`
- `python chapters/05-reduced-order-modeling/src/MakeFigures/example_of_transport.py`
- `python chapters/05-reduced-order-modeling/src/MakeFigures/inverse_problem.py`

## 💻 Core Code

Shared utilities and implementations in `src/lib/` for the finite element method and the non-linear models presented.

## ⚙️ Requirements

- Python ≥ 3.12
- `pyproject.toml` configured with workspace subproject for chapter dependencies
- `requirements.txt` provided for venv/virtualenv compatibility
- Tested with `uv` package manager

## ⏳ Setting up environments

Requires **Python >= 3.12** to work with **jax>=0.5.0**.

Create virtual environment, here are some alternative ways

### Using `uv`

```
uv venv --python 3.12
```

Install libraries (`uv` looks at `.toml` file to find and solve dependencies)

```
uv sync
```

### Using `venv` or `virtualenv`

```
python -m venv .venv
virtualenv .venv
```

Activate virtual environment

```
. .venv/bin/activate
```

Installing libraries with virtual environments created with `venv` or `virtualenv` use the `requirements.txt` file to
get the dependencies:

```
pip install -r requirements.txt
```

In order to be able to run jupyter notebooks with this virtual environment's kernel:

```
python -m ipykernel install --user --name .venv --display-name "mlbook"
```

## 💻 Tested hardware and runtimes

Ubuntu 26.04.1 LTS
Intel® Core™ i9-10885H × 16

approximate runtimes of scripts in `chapters/05-reduced-order-modeling/src/MakeFigures/`:
`diffusion_convergence_rates.py`: 8s
`example_of_diffusion.py`: 1.5s
`example_of_transport.py`: 42s
`inverse_problem.py`: 35s

The different interactive cells in the notebooks might take varying times roughly in this intervals. It is expected to
take around a minute when fitting a new non-linear model or calculating reconstruction errors for different sizes of the
reduced basis.

## 💾 Other software

To save trained models and avoid recomputation the perplexitylab package is used which is under GNU AFFERO GENERAL
PUBLIC LICENSE Version 3, 19 November 2007.

The source code can be found in https://codeberg.org/akuasoma/PerplexityLab. In particular, the commit
`383d25e09c042ec87099b357d0f2b55498343fc8` is used.

