#!/bin/bash
# Example Slurm array around tuning/run_plan.py; adapt partition, resources and environment to your cluster.
# Submit from experiments/cifar10n_airbench/ after preparing the data (see README), e.g.
#   sbatch tuning/slurm_array.sh --plan plans/main.json                # 1800 tuning trainings
#   sbatch tuning/slurm_array.sh --plan plans/lr_ext.json              # 600 tuning trainings
#   sbatch tuning/slurm_array.sh --selection results/selection.json    # 45 final trainings
# Every array task runs its share of the trainings one after another; one training needs < 5 GB of GPU memory.
#SBATCH --job-name=cifar10n
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -u tuning/run_plan.py "$@" --task-id "$SLURM_ARRAY_TASK_ID" --num-tasks "$SLURM_ARRAY_TASK_COUNT"
