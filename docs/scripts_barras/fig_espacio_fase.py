"""Figura espacio_fase: cada radio es un punto en el plano de dos perfiles (banda z), con el radio como color.
Fila 1: elipticidad frente a A2/A0. Fila 2: elipticidad frente a la pendiente del brillo d ln I / d ln a.
Círculo azul: A_LOW (el método, igual a A_EPS del catálogo; se comprueba). Solo diagnóstico: no mide nada.
Adaptado de private/pruebas/inyeccion_brazos/trayectoria.py (sin las reglas descartadas)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

import _estilo as e
from barras import bar, isophotes
from barras import fourier as fou
from barras.cutout import pixscale
from barras.measure import measure_galaxy

BAND = "z"
TIDS = [39627835815496281, 39633286221269526, -5330]
ps = pixscale("desi")
REF = pd.read_parquet(e.ROOT / "outputs/sample/reference_all.parquet").set_index("TARGETID", drop=False)
CAT = pd.read_parquet(e.ROOT / "outputs/bars/bars_reference_desi_rz.parquet").query("BAND == @BAND").set_index("TARGETID")

e.cm.style(e.W2)
fig, axs = plt.subplots(2, 3, figsize=(e.W2, 0.62 * e.W2), layout="constrained")
for c, tid in enumerate(TIDS):
    res = measure_galaxy(REF.loc[tid], e.CUT, band=BAND, reuse_iso=True)
    assert abs(res["a_eps"] - CAT.loc[tid, "A_EPS"]) < 0.01, tid
    T = Table.read(e.CUT / f"{tid}_desi_{BAND}_iso.ecsv")
    a, eps, pa = bar.profiles(T, ps); es = median_filter(eps, 3, mode="nearest")
    aT, IT = np.asarray(T["sma"]) * ps, np.asarray(T["intens"]); okI = (aT > 0) & (IT > 0)
    slope = np.interp(a, aT[okI], np.gradient(savgol_filter(np.log(IT[okI]), 9, 2), np.log(aT[okI])))
    img = fits.getdata(e.CUT / f"{tid}_desi_{BAND}.fits").astype(float)
    sky, _, mask, gal = isophotes.sky_and_mask(img); yy, xx = np.nonzero(gal)
    r, a0, am, bm = fou.polar_modes(img - sky, mask, res["x0"], res["y0"], rmax=np.hypot(xx - res["x0"], yy - res["y0"]).max())
    ok = np.isfinite(a0) & np.isfinite(am[:, 1]); rr = r[ok] * ps
    a2 = savgol_filter(np.hypot(am[ok, 1], bm[ok, 1]) / a0[ok], 10, 2)
    sel = (a >= 2.0) & (a <= min(a.max(), rr.max(), 2.0 * res["a_eps"]))
    A, E = a[sel], es[sel]
    j = int(np.argmin(np.abs(A - res["a_eps"])))
    print(f"{tid}: A_LOW {res['a_eps']:.2f}″ (punto más cercano {A[j]:.2f}″), a de {A.min():.1f} a {A.max():.1f}″")
    for k, X in enumerate((np.interp(A, rr, a2), slope[sel])):
        ax = axs[k, c]
        ax.plot(X, E, color="0.8", lw=0.5, zorder=1)
        sc = ax.scatter(X, E, c=A, cmap="viridis", s=4, zorder=2, lw=0)
        ax.scatter(X[j], E[j], s=40, facecolor="none", edgecolor=e.ISO, lw=1.0, zorder=3)
        ax.set_xlabel(r"$A_2/A_0$" if k == 0 else r"$d\ln I/d\ln a$"); ax.set_ylabel(r"$\varepsilon$")
        if k == 0:
            ax.set_title(f"({'abc'[c]}) {tid}, $A_{{\\rm LOW}} = {res['a_eps']:.1f}''$", fontsize=6.5)
    fig.colorbar(sc, ax=axs[:, c], label=r"$a$ [$''$]", shrink=0.8, aspect=30)
e.save(fig, "espacio_fase")
