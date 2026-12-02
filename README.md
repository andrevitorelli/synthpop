# synthpop

Cheap, empirical population synthesis of galaxy photometry. synthpop learns the conditional
distribution of DES **g, r, i, z** magnitudes and colours given a galaxy's **redshift** and its
**environment**, and uses it to give realistic photometry to galaxies in a simulation (for
example a [GLASS](https://github.com/glass-dev/glass) catalogue).

It models

$$p(y \mid c), \qquad y = (m_i,\ g-r,\ r-i,\ i-z), \qquad c = (z,\ u'),$$

learned from DES Y6 Gold, where $z$ is the photometric redshift and $u'$ is a Gaussianised rank of
the local galaxy overdensity within a redshift slice. No SED fitting, no stellar-population models,
no K-corrections: the baseline is numpy + scikit-learn.

synthpop assigns photometry to galaxies that already exist. It does not decide how many galaxies
there are (number counts and bias belong to the simulation).

## How it works

1. **Data.** A galaxy sample from DES Y6 Gold: dereddened BDF fluxes, star/galaxy and quality
   cuts, DNF photo-z, $16 < m_i \le 23$ (the model is fitted to $m_i \le 23.5$ so the hard
   magnitude edge stays outside the modelled range).
2. **Environment.** Bright galaxies ($i \le 22$) are counted on a HEALPix grid in photo-z slices
   of $\Delta z = 0.1$. Their overdensity is smoothed at a fixed comoving scale $R = 3\,h^{-1}$ Mpc,
   with a normalised convolution that corrects for the survey mask. Each pixel's density is then
   ranked within its slice and Gaussianised: $u' = \Phi^{-1}(\text{rank})$. Ranks remove
   differences in bias, normalisation and shot noise between DES and a simulation, as long as both
   go through the same procedure, which synthpop implements once and reuses.
3. **Model.** A full-covariance Gaussian mixture on $(z, u', y)$, conditioned analytically on
   $(z, u')$. The number of components is chosen by BIC on a spatially held-out part of the sky.
4. **Validation.** Colour–colour contours, colour percentiles vs redshift, i-band counts, and the
   red fraction as a function of environment, on held-out sky.
5. **Application.** For a simulated catalogue (positions + true redshifts): draw DES-like photo-z,
   measure $u'$ from the simulation's own galaxies with the same pipeline, and sample photometry
   from the model, truncated at the same magnitude limits.

On DES Y6 the model reproduces held-out colour distributions and the dependence of the red fraction
on environment. A DES-like GLASS catalogue with synthpop photometry reproduces DES's colour
distributions, n(z) and red-fraction trend. Red and blue galaxies cluster differently on large
scales, as in DES; on scales below the environment smoothing they do not.

## Installation

Requires Python ≥ 3.11.

```bash
git clone git@github.com:andrevitorelli/synthpop.git
cd synthpop
pip install -e ".[dev]"      # package + pytest + ruff
pytest -q                    # offline tests, ~20 s
```

Core dependencies: numpy, scipy, scikit-learn, astropy, healpy, healsparse, h5py, pandas, pyarrow,
pyyaml, matplotlib. Optional extras: `[datalab]` (NOIRLab Data Lab client), `[flow]` (PZFlow).

The GLASS script runs in its own environment, because GLASS and CAMB pull newer numpy versions than
some clusters provide:

```bash
python -m venv .venv-glass
.venv-glass/bin/pip install "glass>=2026.0" glass.ext.camb "camb>=1.5" fitsio healpy pyyaml numpy
```

On clusters whose system Python ships an old numpy/astropy stack, install synthpop in a venv with
`--system-site-packages` and pin numpy/scipy to the system versions.

## Data

synthpop reads the public DES Y6 key-project files (`gold_2024-11-07.hdf5` and the joint mask
`jointmask_DESY6_2024-06-04.hsp`) from
`https://desdr-server.ncsa.illinois.edu/despublic/y6a2_files/y6_psf/final_version/`. Column names
live in `configs/columns.yaml`; all settings (cuts, slices, smoothing, model, seeds) in
`configs/default.yaml`, whose `version` is bumped whenever a cut or the environment definition
changes. Nothing under `data/` is committed; every product gets a `.meta.yaml` with its inputs,
cuts, config hash and git SHA.

## Usage

```bash
C=configs/default.yaml
G=/path/to/gold_2024-11-07.hdf5
M=/path/to/jointmask_DESY6_2024-06-04.hsp

# 1. DES samples: fit sample (3% subsample) and density tracers
synthpop fetch --config $C --gold $G --out data/interim/train.parquet --keep-fraction 0.03
synthpop fetch --config $C --gold $G --sample tracer --output-columns ra dec photoz flux_i \
    --out data/interim/tracer.parquet

# 2. Environment maps; add u' to the fit sample
synthpop density --config $C --tracer data/interim/tracer.parquet --mask $M \
    --frac data/products/frac.npy --out data/products/env_maps.npz \
    --annotate data/interim/train.parquet data/interim/train_env.parquet

# 3. Fit (K by held-out BIC) and validate
synthpop fit --config $C --data data/interim/train_env.parquet --out data/products/cgmm.npz
synthpop validate --config $C --data data/interim/train_env.parquet \
    --model data/products/cgmm.npz --out-dir data/products/validation

# 4. DES reference for simulations (photo-z error model, n(z), tracer densities)
synthpop fetch --config $C --gold $G --out data/interim/refpop.parquet --keep-fraction 0.01 \
    --photoz-range 0 3 --output-columns ra dec photoz photoz_err flux_i
synthpop reference --config $C --sample data/interim/refpop.parquet --mask $M \
    --env-maps data/products/env_maps.npz --out data/products/des_reference.yaml

# 5. Paint a simulated catalogue (FITS or parquet with RA, DEC, Z + a HEALPix footprint map)
.venv-glass/bin/python scripts/glass_des_like.py --reference data/products/des_reference.yaml \
    --out-dir data/glass/run1
synthpop sample --config $C --model data/products/cgmm.npz \
    --reference data/products/des_reference.yaml --galaxies data/glass/run1/catalogue.fits \
    --footprint data/glass/run1/footprint_nside1024.npy --out data/glass/run1/painted.parquet

# 6. Compare with DES
synthpop compare --config $C --data data/interim/train_env.parquet \
    --sim data/glass/run1/painted.parquet --reference data/products/des_reference.yaml \
    --out-dir data/glass/run1/closure
```

`synthpop sample` adds `Z_PHOT`, `ENV`, `HAS_PHOT`, `MAG_G/R/I/Z` (dereddened AB) and
`FLUX_G/R/I/Z` (zero point 30) to the input catalogue. Galaxies outside the model's redshift range
or without a valid environment get `HAS_PHOT = False`. SLURM job scripts for the full pipeline are
in `scripts/slurm/`.

## Layout

```
configs/           default.yaml (settings), columns.yaml (DES column names)
src/synthpop/
  config.py        config loading/validation/hash
  cosmology.py     distances, θ_R(z)
  photometry.py    magnitudes, fluxes, extinction
  data/            HDF5 reader, mask reading, galaxy cuts
  environment/     density maps and ranks (u')
  model/cgmm.py    conditional Gaussian mixture
  validate.py      validation statistics and figures
  reference.py     DES reference for simulations
  apply.py         paint a simulated catalogue
  cli.py           `synthpop` command
scripts/           GLASS catalogue, red/blue C_ℓ comparison, SLURM jobs
tests/             offline tests (synthetic data)
```

## Caveats

- **Photo-z circularity.** DNF photo-z come from the same griz photometry, so colours conditioned on
  photo-z are sharper than colours at fixed true redshift. Simulated galaxies get photometry
  consistent with their drawn photo-z.
- **Truncation.** Only galaxies with $16 < m_i \le 23$ are modelled.
- **Measurement noise.** Faint colours are noise-broadened; no DES-like noise is added to outputs.
- **Environment.** Projected over $\Delta z = 0.1$ and smoothed at 3 h⁻¹ Mpc: diluted, shot-noise
  dominated above z ≈ 0.9, and blind to scales below the smoothing.

## References

DES Y6 Gold: Bechtol et al. 2025, [arXiv:2501.05739](https://arxiv.org/abs/2501.05739).
DNF photo-z: De Vicente, Sánchez & Sevilla-Noarbe 2016, MNRAS 459, 3078.
GLASS: Tessore et al. 2023, OJAp 6, 11, [arXiv:2302.01942](https://arxiv.org/abs/2302.01942).
HEALPix: Górski et al. 2005, ApJ 622, 759.
