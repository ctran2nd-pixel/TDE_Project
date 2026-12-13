#!/usr/bin/env bash
#SBATCH --job-name=TAMS0p8Msun_Z0p0001
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=7-00:00:00
#SBATCH --partition=typhon

set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
./run.sh
