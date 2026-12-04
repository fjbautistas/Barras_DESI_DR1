"""
Bar length and width of every galaxy of a sample, in r, z or both (one row per galaxy and band).

Usage:
    python scripts/measure_bars.py --sample outputs/sample/barred_sample.parquet \\
        --output outputs/bars/bars.parquet --band rz --n-jobs 8

The output has the columns of CATALOG (README); --all-columns keeps everything that
measure_image returns (centre, a_eps_peak, r_phi, disc, ...), to check the method.

On a cluster, download first on a node with internet, then measure in blocks
(one job per block) and join them with scripts/merge_bars.py:
    python scripts/measure_bars.py --sample ... --output ... --download-only --n-jobs 4
    python scripts/measure_bars.py --sample ... --output outputs/bars/bars.parquet \\
        --n-chunks 100 --chunk $SLURM_ARRAY_TASK_ID --n-jobs $SLURM_CPUS_PER_TASK
Block k is written as bars_chunk{k:03d}.parquet next to --output.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from barras import cutout
from barras.measure import A_MIN, BITS, measure_galaxy
from barras.utils import write_provenance

CATALOG = {  # output column: measure_image key; sizes observed (on the sky, PSF in) [arcsec]
    "TARGETID": "TARGETID", "RA": "RA", "DEC": "DEC", "Z": "Z", "BAND": "band",
    "A_EPS": "a_eps", "A_EPS_ERR": "a_eps_err", "A_EVEN": "a_even", "A_EVEN_ERR": "a_even_err",
    "B_OBS": "b_bar", "B_OBS_ERR": "b_bar_err", "PA_BAR": "pa_bar", "PSF": "psf", "R50": "R50", "R90": "R90",
    "BAR_BITS": "bits",
}


def _run(row, band, args):
    """One galaxy in one band; a failure is returned as (TARGETID band, error) so the others go on."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if args.download_only:
                size = int(cutout.cutout_size(row.SHAPE_R, args.survey))
                cutout.download(row.RA, row.DEC, size, args.cutouts, str(row.TARGETID), args.survey, band)
                return {"TARGETID": row.TARGETID}
            return measure_galaxy(row, args.cutouts, args.survey, args.a_min, band, args.reuse_iso)
    except Exception as err:
        return f"{row.TARGETID} {band}", repr(err)


def flag_rz(bars, tol=0.15):
    """Set the rz bit where the r and z semi-lengths of a galaxy differ by more than tol."""
    a = bars.pivot(index="TARGETID", columns="band", values="a_eps")
    if not {"r", "z"} <= set(a.columns):
        return bars
    off = (a["r"] / a["z"] - 1).abs() > tol
    bars["bits"] |= BITS["rz"] * bars["TARGETID"].map(off).fillna(False).astype(int)
    return bars


def main():
    p = argparse.ArgumentParser(description="Bar measurements")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cutouts", type=Path, default=Path("outputs/cutouts"))
    p.add_argument("--survey", choices=["desi", "sdss"], default="desi")
    p.add_argument("--band", choices=["r", "z", "rz"], default="rz", help="r: deeper; z: follows the stellar mass")
    p.add_argument("--targetid", type=int, nargs="*", help="Only these galaxies")
    p.add_argument("--a-min", type=float, default=A_MIN)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--n-chunks", type=int, default=1)
    p.add_argument("--chunk", type=int, default=0, help="Block to measure, 0 … n-chunks − 1")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--reuse-iso", action="store_true", help="Read the isophotes of an earlier run (seconds, same result)")
    p.add_argument("--all-columns", action="store_true", help="Keep every measured quantity, not only CATALOG")
    args = p.parse_args()

    sample = pd.read_parquet(args.sample)
    if args.targetid:
        sample = sample[sample["TARGETID"].isin(args.targetid)]
    if args.n_chunks > 1:
        sample = sample.iloc[np.array_split(np.arange(len(sample)), args.n_chunks)[args.chunk]]
        args.output = args.output.with_name(f"{args.output.stem}_chunk{args.chunk:03d}.parquet")

    tasks = [delayed(_run)(row, band, args) for row in sample.itertuples() for band in args.band]
    results = list(tqdm(Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(tasks), total=len(tasks),
                        desc="download" if args.download_only else "measure", unit="gal·band"))
    rows = [r for r in results if isinstance(r, dict)]
    failed = dict(r for r in results if isinstance(r, tuple))
    print(f"{'downloaded' if args.download_only else 'measured'} {len(rows)} / {len(sample) * len(args.band)}"
          f" (galaxies × bands), failed {len(failed)}")
    if args.download_only:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    order = {(t, band): i for i, (t, band) in enumerate((t, band) for t in sample["TARGETID"] for band in args.band)}
    rows.sort(key=lambda r: order[(r["TARGETID"], r["band"])])  # slow galaxies finish last; output keeps input order
    bars = flag_rz(pd.DataFrame(rows))
    if not args.all_columns:
        bars = bars[list(CATALOG.values())].set_axis(list(CATALOG), axis=1)
    bars.to_parquet(args.output, index=False)
    write_provenance(args.output, "measure_bars.py", {"sample": args.sample},
                     {"survey": args.survey, "band": args.band, "a_min_arcsec": args.a_min, "targetid": args.targetid,
                      "chunk": args.chunk, "n_chunks": args.n_chunks},
                     {"input": len(sample), "measured": len(rows), "failed": failed})


if __name__ == "__main__":
    main()
