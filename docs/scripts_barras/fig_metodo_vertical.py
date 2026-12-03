"""Figura metodo_vertical: el método en una columna (tools/steps.show_method) para la galaxia ejemplo
y una al azar de las 448, en r y z, con la referencia visual. Imprime a, b, PSF y bits de cada banda."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from barras.cutout import pixscale
from barras.measure import measure_galaxy
from tools import steps

ROOT = Path(__file__).resolve().parents[2]
CUT, OUT = ROOT / "outputs/cutouts", Path(__file__).resolve().parents[1] / "figures_barras"
REF = pd.read_parquet(ROOT / "outputs/sample/reference_all.parquet").set_index("TARGETID", drop=False)

for k, tid in enumerate((39627835815496281, 39628147292897842)):
    row = REF.loc[tid]
    res = {b: measure_galaxy(row, CUT, band=b, reuse_iso=True) for b in "rz"}
    fig = steps.show_method(res, tid, CUT, pixscale("desi"), a_ref=row.a_ref)
    fig.savefig(OUT / f"metodo_vertical_{k}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    for b, r in res.items():
        print(f"{tid} {b}: a = {r['a_eps']:.2f} ± {r['a_eps_err']:.2f}″  b = {r['b_bar']:.2f}″  "
              f"PSF {r['psf']:.2f}″  bits {r['bits']}  (Valeria {row.a_ref:.2f}″)")
