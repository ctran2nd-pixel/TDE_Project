#!/usr/bin/env bash
#SBATCH --job-name=pertde-scan
#SBATCH --output=logs/scan_%A_%a.out
#SBATCH --error=logs/scan_%A_%a.err
#SBATCH --array=0-19%1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#
# Parameter scan on the cluster.
#
# Two settings above are deliberate and are the ones people get wrong:
#
#   --time=24:00:00
#       The maximum for the `short` QOS tier. A tight walltime estimate buys
#       nothing and costs the whole run when a task overshoots: a job killed at
#       90% completion has produced nothing extra over one killed at 10%.
#       Default to the tier maximum and let the scheduler reclaim early exits.
#
#   --array=0-19%1
#       The `%1` caps concurrency at one task at a time. Some cluster
#       configurations kill every sibling task in an array when one fails, so an
#       unbounded array can lose a day of completed work to a single bad point.
#       Raise it once you have watched an array survive a failure.
#
# The scan checkpoints after every point and resumes by default, so requeueing
# this script after a timeout continues where it stopped. That is what makes the
# conservative array settings cheap.
#
# Usage:
#   mkdir -p logs
#   sbatch scripts/scan.sbatch

set -euo pipefail

PY="${PY:-/home/zihanz/anaconda3/bin/python3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$ROOT/results/scan}"

# Keep the linear algebra single-threaded per task; numpy would otherwise
# oversubscribe the allocated cores and run slower, not faster.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p "$OUT" "$ROOT/logs"

echo "host      : $(hostname)"
echo "task      : ${SLURM_ARRAY_TASK_ID:-0} / ${SLURM_ARRAY_TASK_COUNT:-1}"
echo "commit    : $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "output    : $OUT"

"$PY" "$ROOT/scripts/run_scan.py" \
    --out "$OUT" \
    --star MAMS0p5Msun,MAMS1Msun,MAMS2Msun \
    --Rp 5.5,6,6.5,7,8,9,10,12,14,16,18,20,22,25 \
    --spin -0.99,-0.5,0,0.5,0.99 \
    --N 2001 \
    --n-particles 400000 \
    --shard "${SLURM_ARRAY_TASK_ID:-0}" \
    --n-shards "${SLURM_ARRAY_TASK_COUNT:-1}"

echo "done"
