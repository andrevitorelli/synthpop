#!/bin/bash
#SBATCH --job-name=synthpop-glass
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=data/products/glass_sample_%j.log
# DES-like GLASS catalogue (own venv .venv-glass) -> synthpop sample.
# Needs data/products/des_reference.yaml (synthpop fetch --photoz-range 0 3 ... ; synthpop reference ...)
# and the model data/products/cgmm.npz. If compute nodes have no internet access, pre-cache healpy's
# pixel windows first: python -c "import healpy as hp; [hp.pixwin(n) for n in (512,1024,2048,4096)]"
# Submit from the repo root: sbatch --partition=<partition> scripts/slurm/glass_sample.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "== start $(date -Is) on $(hostname), code $(git rev-parse --short HEAD) $(git status --porcelain | grep -q . && echo dirty)"
SECONDS=0
.venv-glass/bin/python scripts/glass_des_like.py --reference data/products/des_reference.yaml --out-dir data/glass/des_like_v1 --nside 1024 --lmax 2048 --seed 1
echo "  glass: ${SECONDS} s"; SECONDS=0
.venv/bin/synthpop sample --config configs/default.yaml --model data/products/cgmm.npz --reference data/products/des_reference.yaml --galaxies data/glass/des_like_v1/catalogue.fits --footprint data/glass/des_like_v1/footprint_nside1024.npy --out data/glass/des_like_v1/catalogue_synthpop.parquet
echo "  sample: ${SECONDS} s"
echo "== done $(date -Is)"
