"""
Final bar of every galaxy from its r and z measurements (src.measure.combine_bands):
mean length, error from |r − z| and the scatter against the reference, and flags.

Usage:
    python scripts/combine_bands.py --r outputs/bars/bars.parquet --z outputs/bars/bars_z.parquet \\
        --output outputs/bars/bars_rz.parquet
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.measure import combine_bands
from src.utils import write_provenance


def main():
    p = argparse.ArgumentParser(description="Combine the r and z bars")
    p.add_argument("--r", type=Path, required=True)
    p.add_argument("--z", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    r, z = (pd.read_parquet(f).set_index("TARGETID") for f in (args.r, args.z))
    ids = r.index.intersection(z.index)
    out = pd.DataFrame(combine_bands(r.loc[ids], z.loc[ids]))
    out = out.join(r.loc[ids, ["Z", "pa_bar", "W_bar", "eps_disc", "R50", "R90", "R50_ell", "R90_ell"]])
    out.reset_index().to_parquet(args.output, index=False)
    write_provenance(args.output, "combine_bands.py", {"r": args.r, "z": args.z}, {},
                     {"r": len(r), "z": len(z), "combined": len(out)})
    print(f"{len(out)} galaxies with r and z ({len(r)} r, {len(z)} z)")


if __name__ == "__main__":
    main()
