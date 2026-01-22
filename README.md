# Based on code from: https://github.com/ekawecki/Monge--Ampere by Ellya Kawecki
Author: Anna Peruso

# NVFEM-OT Environment Setup

This project requires a Python environment with FEniCSx and related packages. Follow the instructions below to set it up.

---

## 1. Install Miniforge (if not already installed)

Miniforge is a minimal Conda installer. Download and install it from:

[https://github.com/conda-forge/miniforge](https://github.com/conda-forge/miniforge)

Make sure the `conda` command is available after installation.

---

## 2. Set up the environment (first time only)

Run the provided bash script to create the virtual environment and install all required packages:

```
chmod +x setup_env.sh
./setup_env.sh
conda activate venv_NVFEM_OT
```

## 3. Activate the environment

Run the provided bash script to activate the virtual environment:

```
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate venv_NVFEM_OT
```
