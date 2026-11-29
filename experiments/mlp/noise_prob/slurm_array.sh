#!/bin/bash
# Example Slurm array for the cells of Figure 10. Adapt partition, resources and environment to your cluster.
# Submit from experiments/mlp/noise_prob/, e.g.
#   sbatch --array=0-19 slurm_array.sh noise_prob_ablation.py    # panel (a) and our curves of panel (b), 20 cells
#   sbatch --array=0-9 slurm_array.sh spectra_mlp.py             # SPECTRA curves of panel (b), 10 cells
# One array task is one cell: 300 search runs, 15 selection runs and 10 report runs. CPU only, 12 runs in parallel.
#SBATCH --job-name=mlp-noise-prob
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$1" index "$SLURM_ARRAY_TASK_ID" --jobs "$SLURM_CPUS_PER_TASK"
