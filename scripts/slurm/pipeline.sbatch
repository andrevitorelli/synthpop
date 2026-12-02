#!/bin/bash
#SBATCH --job-name=synthpop-pipeline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=data/products/pipeline_%j.log
# DES pipeline: fetch (patch, 3% fit sample, tracer) -> density + annotate -> fit -> validate.
# Submit from the repo root, with the DES Y6 file locations in the environment:
#   SYNTHPOP_GOLD=/path/to/gold_2024-11-07.hdf5 SYNTHPOP_MASK=/path/to/jointmask_DESY6_2024-06-04.hsp \
#       sbatch --partition=<partition> scripts/slurm/pipeline.sbatch
# Small, short resource requests often start sooner on a busy cluster (backfill).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
G="${SYNTHPOP_GOLD:?set SYNTHPOP_GOLD to the DES Y6 Gold HDF5 file}"
M="${SYNTHPOP_MASK:?set SYNTHPOP_MASK to the DES Y6 joint mask}"
S=.venv/bin/synthpop
C=configs/default.yaml
echo "== start $(date -Is) on $(hostname), code $(git rev-parse --short HEAD) $(git status --porcelain | grep -q . && echo dirty)"
SECONDS=0
$S fetch --config $C --gold $G --out data/interim/patch_ra50-60_dec-42-36_training.parquet --ra-range 50 60 --dec-range -42 -36
$S fetch --config $C --gold $G --out data/interim/full_training_keep0.03.parquet --keep-fraction 0.03
$S fetch --config $C --gold $G --sample tracer --output-columns ra dec photoz flux_i --out data/interim/tracer.parquet
$S density --config $C --tracer data/interim/tracer.parquet --mask $M --frac data/products/frac_nside2048.npy --out data/products/env_maps.npz --annotate data/interim/full_training_keep0.03.parquet data/interim/full_training_keep0.03_env.parquet --annotate data/interim/patch_ra50-60_dec-42-36_training.parquet data/interim/patch_ra50-60_dec-42-36_training_env.parquet
echo "  data: ${SECONDS} s"; SECONDS=0
$S fit --config $C --data data/interim/full_training_keep0.03_env.parquet --out data/products/cgmm.npz
echo "  fit: ${SECONDS} s"; SECONDS=0
$S validate --config $C --data data/interim/full_training_keep0.03_env.parquet --model data/products/cgmm.npz --out-dir data/products/validation
echo "  validate: ${SECONDS} s"
echo "== done $(date -Is)"
