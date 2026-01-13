#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="venv_NVFEM_OT"


if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "ERROR: 'conda' not found."
    echo "Please install Miniforge / Miniconda / Anaconda and ensure 'conda' is on your PATH."
    exit 1
fi


if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "Environment '$ENV_NAME' already exists. Updating packages..."
    conda activate "$ENV_NAME"

    conda install -c conda-forge -y \
        python=3.10 \
        fenics-dolfinx \
        fenics-ufl \
        gmsh \
        mpi4py \
        numpy \
        scipy \
        matplotlib \
        scifem

    echo "Updating gmsh Python API (pip)..."
    pip install -U gmsh
else
    echo "Creating environment '$ENV_NAME'..."
    conda create -n "$ENV_NAME" -c conda-forge -y \
        python=3.10 \
        fenics-dolfinx \
        fenics-ufl \
        gmsh \
        mpi4py \
        numpy \
        scipy \
        matplotlib \
        scifem

    echo "Installing gmsh Python API (pip)..."
    conda activate "$ENV_NAME"
    pip install -U gmsh
fi

echo
echo "Done. To use it, run:"
echo "  conda activate $ENV_NAME"
