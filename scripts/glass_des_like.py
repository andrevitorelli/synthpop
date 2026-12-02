"""Generate a DES-like GLASS galaxy catalogue (positions + true redshifts) for synthpop.

The galaxy surface density and true-z n(z) come from the synthpop DES reference
(``synthpop reference``), so that after DES-like photo-z are drawn (``synthpop sample``) the
catalogue reproduces the DES population's n(z_phot). Galaxies trace a log-normal matter field
with a linear bias (monopole of the biased contrast removed, so clipping of 1 + bδ < 0
does not raise the mean density). No lensing: synthpop only needs positions and redshifts.

Runs in its own environment (does not import synthpop):

    pip install "glass>=2026.0" glass.ext.camb "camb>=1.5" fitsio healpy pyyaml numpy

Usage
-----
    python scripts/glass_des_like.py --reference des_reference.yaml --out-dir glass_run \
        [--ra 40 80 --dec -55 -35 --nside 1024 --lmax 2048 --bias 1.3 --seed 1]

Outputs (in --out-dir): ``catalogue.fits`` (RA, DEC, Z, SHELL), ``footprint_nside<N>.npy``
(RING visibility map, 1 inside the footprint), and ``run.yaml`` (parameters + provenance).
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import yaml

# Planck 2018 (TT,TE,EE+lowE+lensing+BAO), as in astropy.cosmology.Planck18 used by synthpop.
PLANCK18 = {"H0": 67.66, "ombh2": 0.02242, "omch2": 0.11933, "ns": 0.9665, "As": 2.105e-9,
            "mnu": 0.06}  # fmt: skip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--reference", required=True, help="synthpop DES reference YAML")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ra", type=float, nargs=2, default=(40.0, 80.0), metavar=("MIN", "MAX"))
    p.add_argument("--dec", type=float, nargs=2, default=(-55.0, -35.0), metavar=("MIN", "MAX"))
    p.add_argument("--nside", type=int, default=1024, help="matter-field HEALPix nside")
    p.add_argument("--lmax", type=int, default=2048)
    p.add_argument("--ncorr", type=int, default=3, help="correlated neighbouring shells")
    p.add_argument("--z-max", type=float, default=2.0)
    p.add_argument("--dz-shell", type=float, default=0.05)
    p.add_argument("--bias", type=float, default=1.3, help="linear galaxy bias")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import camb
    import glass
    import glass.ext.camb
    import healpy as hp

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    ref = yaml.safe_load(Path(args.reference).read_text())
    z_edges = np.asarray(ref["z_edges"])
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    nz_arcmin2 = np.asarray(ref["nz_true_deg2"]) / 3600.0  # dN/dz per arcmin²

    # Footprint (RA/Dec box) as a RING visibility map at the field nside.
    npix = hp.nside2npix(args.nside)
    pra, pdec = hp.pix2ang(args.nside, np.arange(npix), lonlat=True)
    vis = ((pra >= args.ra[0]) & (pra < args.ra[1]) & (pdec >= args.dec[0])
           & (pdec < args.dec[1])).astype(np.float64)  # fmt: skip
    area = vis.sum() * hp.nside2pixarea(args.nside, degrees=True)
    np.save(out / f"footprint_nside{args.nside}.npy", vis)
    print(f"footprint: {area:.1f} deg^2", flush=True)

    # Cosmology and matter spectra.
    pars = camb.set_params(H0=PLANCK18["H0"], ombh2=PLANCK18["ombh2"], omch2=PLANCK18["omch2"],
                           ns=PLANCK18["ns"], As=PLANCK18["As"], mnu=PLANCK18["mnu"],
                           NonLinear=camb.model.NonLinear_both)  # fmt: skip
    zgrid = glass.redshift_grid(0.0, args.z_max, dz=args.dz_shell)
    shells = glass.linear_windows(zgrid)
    print(f"{len(shells)} shells; computing matter Cls (lmax={args.lmax}) ...", flush=True)
    cls = glass.ext.camb.matter_cls(pars, args.lmax, shells, limber=True)
    cls = glass.discretized_cls(cls, nside=args.nside, lmax=args.lmax, ncorr=args.ncorr)
    fields = glass.lognormal_fields(shells)
    gls = glass.solve_gaussian_spectra(fields, cls)
    matter = glass.generate(fields, gls, args.nside, ncorr=args.ncorr, rng=rng)
    print(f"spectra ready after {time.time() - t0:.0f} s", flush=True)

    # Expected galaxies per shell from the DES true-z n(z).
    ngal = glass.partition(zc, nz_arcmin2, shells)
    print(f"mean density {ngal.sum():.3f} arcmin^-2 (reference: "
          f"{ref['population']['density_deg2_all_z'] / 3600:.3f})", flush=True)  # fmt: skip

    n_total = 0
    with glass.write_catalog(out / "catalogue.fits") as writer:
        for i, delta in enumerate(matter):
            positions = glass.positions_from_delta(
                ngal[i], delta, args.bias, vis, remove_monopole=True, rng=rng
            )
            for lon, lat, count in positions:
                if count == 0:
                    continue
                z = glass.redshifts(count, shells[i], rng=rng)
                writer.write(
                    RA=lon.astype(np.float64),
                    DEC=lat.astype(np.float64),
                    Z=z.astype(np.float64),
                    SHELL=np.full(count, i, dtype=np.int16),
                )
                n_total += int(count)
            print(f"shell {i + 1}/{len(shells)} z_eff={shells[i].zeff:.3f} total={n_total:,}",
                  flush=True)  # fmt: skip

    run = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference": str(Path(args.reference).resolve()),
        "args": {k: list(v) if isinstance(v, tuple) else v for k, v in vars(args).items()},
        "cosmology": PLANCK18,
        "footprint_area_deg2": float(area),
        "n_galaxies": int(n_total),
        "density_deg2": float(n_total / area),
        "glass_version": str(glass.__version__),
        "runtime_s": round(float(time.time() - t0), 1),
    }
    (out / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False))
    print(f"wrote {n_total:,} galaxies ({n_total / area:.0f} deg^-2) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
