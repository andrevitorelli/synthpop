# CLAUDE.md — synthpop

## What this project is

`synthpop` is a **cheap, simple empirical population-synthesis model** for galaxy photometry.
Given a galaxy's redshift and its environment on a density map, it draws plausible
DES **g, r, i, z** magnitudes/fluxes with realistic colours.

The target object is the conditional density

    p(y | c),   y = (m_i, g−r, r−i, i−z),   c = (z, u′)

learned from DES Y6 Gold. You sample from it at the positions and redshifts of galaxies placed on an
external density map (e.g. a simulation or lognormal field).

**Scope discipline:** keep it simple. No SED fitting, no SPS codes, no K-correction machinery,
no deep-learning frameworks unless explicitly requested. The baseline is numpy + scikit-learn.
A normalizing flow (PZFlow) is an optional later upgrade, not the default.

The repository starts empty. Build it in the order given under **Milestones**.

---

## Notation (use these names consistently in code, docstrings and plots)

| Symbol | Code name | Meaning |
|---|---|---|
| z | `z` | redshift (DES wide: DNF photo-z point estimate; see Caveats) |
| Δz | `dz_slice` | width of the redshift slices used to define environment (default 0.1) |
| R | `r_smooth` | comoving transverse smoothing scale, h⁻¹ Mpc (default 3) |
| θ_R(z) | `theta_smooth` | angular smoothing scale in a slice, θ_R = R / D_M(z_mid) |
| n_pix | `counts` | tracer counts per HEALPix pixel |
| f_pix | `frac` | unmasked fraction of the pixel (footprint × foreground mask) |
| δ_g | `delta` | tracer overdensity, δ_g = n_pix/(f_pix · n̄) − 1, then smoothed |
| u | `rank` | percentile of δ_g within its z slice, u ∈ (0, 1) |
| u′ | `env` | Gaussianised rank, u′ = Φ⁻¹(u) — **this is the model's environment input** |
| c | `cond` | conditioning vector (z, u′) |
| y | `phot` | (m_i, g−r, r−i, i−z), dereddened AB magnitudes / colours |
| K | `n_components` | number of GMM components (default 30) |

All magnitudes are **AB and dereddened** unless a variable name explicitly says `obs` or `red`.

---

## Core design decisions (do not change without asking)

1. **Model magnitudes + colours, not linear fluxes.** Convert to fluxes only at the output stage.
   DES catalogue fluxes use zero point 30: m = 30 − 2.5 log₁₀(F). Verify this against the Y6 Gold docs
   and keep it in `photometry.py` as a single constant.
2. **Condition on the density *rank* u′, never on raw δ.** Galaxy overdensity in DES and the density
   in the user's map differ in bias, normalisation, shot noise and smoothing. Ranks within a slice remove
   most of that mismatch. The data and the target map must be ranked with an identical procedure
   (same Δz, same R, same projection), implemented once and reused.
3. **Environment is a projected quantity.** Photo-z errors force slices of Δz ≳ σ_z. When applying the
   model to a 3D map, project the map over the same slice width before ranking. Never rank a thin 3D
   shell against data ranks from thick photo-z slices.
4. **Baseline model = conditional GMM.** Fit a full-covariance `sklearn.mixture.GaussianMixture`
   to the joint x = (z, u′, y) (6D). Then condition analytically on c. For component k:
   - w_k(c) ∝ π_k 𝒩(c; μ_c,k, Σ_cc,k)
   - μ_{y|c},k = μ_y,k + Σ_yc,k Σ_cc,k⁻¹ (c − μ_c,k)
   - Σ_{y|c},k = Σ_yy,k − Σ_yc,k Σ_cc,k⁻¹ Σ_cy,k

   Compute the weights in log space (logsumexp) and use Cholesky solves, not explicit inverses.
5. **Empirical lookup baseline** (`model/lookup.py`) exists as a sanity check. It bins in (z, u), draws a
   real galaxy, and shifts its magnitudes by the distance-modulus difference to the target z.
   Colours are left unchanged, so keep the bins narrow.
6. **Flux limit.** The fitted density is p(y | c, detected). Sampling must apply the same
   magnitude limit as training (config `mag_limit_i`) by rejection, and the output metadata must state it.
7. **Number counts are out of scope.** synthpop assigns photometry to galaxies that already exist.
   It does not decide how many galaxies sit in a pixel (n(z), bias).

---

## Data

- **DES Y6 Gold** (public; Bechtol et al. 2025, [arXiv:2501.05739](https://arxiv.org/abs/2501.05739)).
  About 669M objects over ~5000 deg² grizY, i ≈ 23.4 at S/N = 10 for extended sources.
  Access is via the NOIRLab Data Lab (`astro-datalab` query client, DR2 schema, `y6_gold` table) or
  LIneA's LSDB/HATS copy.
  **Do not hardcode column names in module code.** Put them in `configs/columns.yaml` after checking
  the live schema. Needed columns: RA/Dec, multi-epoch model-fit (BDF) griz fluxes and errors,
  E(B−V) and per-band extinction coefficients, star/galaxy classifier, quality flags, DNF photo-z.
- **Footprint / foreground masks and survey property maps** released with Y6 Gold (healsparse).
  These are required for f_pix.
- **Optional: DES deep fields** (Hartley et al. 2022, [arXiv:2012.12824](https://arxiv.org/abs/2012.12824)).
  5.88 deg², ugrizJHKs. Use them for a less circular p(y | z) (see Caveats). Not needed for v0.
- **Subsample.** Pull a few million galaxies for the colour model, never the full catalogue.
  The density tracer can be a separate, brighter, full-footprint query (e.g. i < 22).
- **Storage.** Everything under `data/` is git-ignored: `data/raw/`, `data/interim/`, `data/products/`.
  Every product gets a sidecar `*.meta.yaml` recording the exact SQL, query date, cuts, config hash
  and code git SHA.

---

## Planned layout

```
synthpop/
├── CLAUDE.md
├── pyproject.toml            # package + deps; extras: [dev], [flow]
├── configs/
│   ├── default.yaml          # cosmology, dz_slice, r_smooth, nside, mag limits, n_components, seeds
│   └── columns.yaml          # DES column-name mapping (verified against schema)
├── src/synthpop/
│   ├── __init__.py
│   ├── config.py             # load/validate YAML (dataclasses), config hash
│   ├── cosmology.py          # astropy cosmology wrapper (default Planck18), D_M, distance modulus
│   ├── photometry.py         # mag<->flux (ZP=30), dereddening, colour vector packing/unpacking
│   ├── data/
│   │   ├── query.py          # Data Lab / LSDB queries, random subsampling, caching to parquet
│   │   └── clean.py          # galaxy selection, flags, deredden, mag_limit_i
│   ├── environment/
│   │   ├── density.py        # tracer counts → mask-corrected δ_g on HEALPix, smoothing at fixed R
│   │   └── rank.py           # per-slice percentile + Φ⁻¹; shared by data and target maps
│   ├── model/
│   │   ├── cgmm.py           # ConditionalGMM: fit, condition, sample, logpdf, save/load (.npz)
│   │   └── lookup.py         # empirical (z, u)-binned resampler baseline
│   ├── apply.py              # target map + galaxy (ra, dec, z) → u′ → sampled phot → fluxes
│   ├── validate.py           # diagnostic plots/statistics data vs model
│   └── cli.py                # `synthpop fetch|density|fit|sample|validate`
├── tests/
├── notebooks/                # exploration only; nothing in src/ may import from here
└── data/                     # git-ignored
```

---

## Milestones (build in this order)

1. **Scaffold.** pyproject (Python ≥ 3.11), config loading, `photometry.py`, `cosmology.py`, tests.
2. **ConditionalGMM on synthetic data.** Implement and test against analytic cases before touching DES.
3. **Data fetch + clean.** Small sky patch first (~50 deg²), then the subsample over the full footprint.
4. **Environment.** Density, ranking, and a test that ranks are invariant to monotonic transforms of δ.
5. **Fit + validate on DES.** Choose K by BIC on a held-out set. Run the validation suite.
6. **apply.py.** End-to-end on a toy lognormal map (healpy `synfast` per slice is enough).
7. *(Optional)* Deep-field p(y | z) with wide-field environment reweighting, and a PZFlow backend
   ([arXiv:2405.04740](https://arxiv.org/abs/2405.04740)) behind the same interface as `ConditionalGMM`.

---

## Validation (validate.py must produce all of these, per z slice)

- g−r vs r−i and r−i vs i−z: data vs model contours
- Median and 16/84 percentiles of each colour against z
- i-band number counts (normalised) against magnitude
- Red fraction against u (red/blue split by a fixed colour–magnitude cut stored in config).
  The trend must be monotonic and its amplitude should match the data.
- Same plots on a held-out sky patch (spatial split, not random rows)
- A scalar summary per slice: held-out mean log-likelihood

---

## Caveats to keep visible in docs and output metadata

- **Photo-z circularity.** DNF z is derived from the same griz being modelled, so p(y | z_phot) is
  sharper and more template-like than p(y | z_true). That's fine for "plausible" colours.
  For realistic scatter, use the deep-field route (Milestone 7).
- **Truncation.** The model only knows galaxies brighter than `mag_limit_i`.
- **Measurement noise.** Faint-end colours are noise-broadened. Config `snr_min` controls the training cut.
  Adding DES-like noise to outputs is a separate, optional step (depth maps or Y6 Balrog,
  [arXiv:2501.05683](https://arxiv.org/abs/2501.05683)).
- **Environment dilution.** Projected density over Δz ≈ 0.1 weakens the environment signal.
  This is expected, not a bug.

---

## Coding conventions

- Python ≥ 3.11, type hints everywhere, numpy-style docstrings that define every symbol (use the
  notation table).
- Core deps: numpy, scipy, scikit-learn, astropy, healpy, healsparse, pandas/pyarrow, pyyaml,
  matplotlib, `astro-datalab`. Ask before adding anything heavier.
- Randomness: pass `numpy.random.Generator` objects explicitly. No global seeding, no `np.random.*`
  legacy calls.
- Units: angles in degrees at interfaces, radians internally; distances in h⁻¹ Mpc. State the units
  in the docstring.
- Persistence: models as `.npz` plus JSON/YAML metadata. **No pickle.** Tables as parquet.
- No silent behaviour changes. Any change to cuts, slicing, smoothing or ranking must bump
  `configs/default.yaml` and be noted in the commit message.
- Keep functions pure where practical. I/O lives in `data/query.py`, `cli.py` and explicit
  save/load methods only.

## Testing

- `pytest`. Tests must run offline with no DES download (synthetic data, fixtures under `tests/data/`
  kept < 1 MB).
- Required tests:
  - GMM conditioning matches the analytic result for K = 1. For K > 1, a Monte Carlo check
    (sample the joint, select a thin slab in c, compare conditional moments).
  - Conditional weights sum to 1 and stay finite for c far outside the training range.
  - Rank invariance under monotonic transforms of δ. u′ is ~𝒩(0, 1) per slice.
  - Mask correction: a uniform random catalogue on a masked footprint gives δ_g ≈ 0.
  - θ_R(z) = R / D_M(z): check against astropy.
  - mag↔flux round-trip and dereddening sign.

## Commands

```bash
pip install -e ".[dev]"        # install
pytest -q                      # tests
ruff check . && ruff format .  # lint/format
synthpop fetch    --config configs/default.yaml
synthpop density  --config configs/default.yaml
synthpop fit      --config configs/default.yaml
synthpop validate --config configs/default.yaml
synthpop sample   --config configs/default.yaml --map <map.fits> --galaxies <cat.parquet> --out <out.parquet>
```

## Don'ts

- Don't query the full 669M-row catalogue.
- Don't condition on raw δ or on matter density directly.
- Don't fit in linear flux space.
- Don't commit anything under `data/`, or credentials (Data Lab tokens live in the user's environment,
  never in the repo).
- Don't introduce K-corrections, SPS templates or deep-learning frameworks into the baseline.

## References

- Bechtol et al. 2025 — DES Y6 Gold: [arXiv:2501.05739](https://arxiv.org/abs/2501.05739)
- Hartley et al. 2022 — DES Y3 Deep Fields: [arXiv:2012.12824](https://arxiv.org/abs/2012.12824)
- Everett et al. / DES Y6 Balrog: [arXiv:2501.05683](https://arxiv.org/abs/2501.05683)
- Crenshaw et al. 2024 — PZFlow: [arXiv:2405.04740](https://arxiv.org/abs/2405.04740)
