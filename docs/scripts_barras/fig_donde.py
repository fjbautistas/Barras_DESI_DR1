"""Figura donde: qué hay después de la barra decide qué criterio marca su extremo (banda z, 4 casos de las 448).
Filas: (1) imagen asinh con la barra sobre x; (2) mapa de exceso I - A0(r); (3) elipticidad; (4) fase phi2 relativa.
Radios leídos de tablas ya calculadas (ningún número a mano):
  A_LOW            el método (measure_galaxy, igual a A_OBS del catálogo; se comprueba)
  inflexiones      data/data_barras/inflexiones_448.parquet (A_INF_PHI, A_INF_I)
  R_b              data/data_barras/contraste_448.parquet (R_B_B, Cuomo/Aguerri, interpretación provisional)
Referencia visual (Valeria): solo dibujada, negro a trazos."""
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
CASOS = [(39627835815496281, "brazos que giran"), (-6402, "barra aislada"),
         (39633325383484373, r"hombro de $\varepsilon$"), (-5330, "anillo alineado")]
ps = pixscale("desi")
REF = pd.read_parquet(e.ROOT / "outputs/sample/reference_all.parquet").set_index("TARGETID", drop=False)
INF = pd.read_parquet(e.DATA / "inflexiones_448.parquet").query("BAND == @BAND").set_index("TARGETID")
CON = pd.read_parquet(e.DATA / "contraste_448.parquet").query("BAND == @BAND").set_index("TARGETID")
CAT = pd.read_parquet(e.ROOT / "outputs/bars/bars_reference_desi_rz.parquet").query("BAND == @BAND").set_index("TARGETID")
R = [(r"$A_{\rm LOW}$ (pico de $\varepsilon$)", "A_LOW", e.ISO, "-", 1.0),
     (r"inflexión de $\varphi_2$", "A_INF_PHI", e.COMB, (0, (1, 1)), 1.0),
     (r"$R_b$ barra/interbarra", "R_B_B", e.FOU, (0, (4, 1.5)), 0.9),
     (r"inflexión de $\ln I$", "A_INF_I", e.DEC, (0, (2, 1, 5, 1)), 0.9)]

e.cm.style(e.W2)
fig, axs = plt.subplots(4, 4, figsize=(e.W2, 0.9 * e.W2), gridspec_kw=dict(height_ratios=[1, 1, 0.62, 0.62], hspace=0.1, wspace=0.3, top=0.88, bottom=0.07, left=0.08, right=0.99))
for c, (tid, caso) in enumerate(CASOS):
    row = REF.loc[tid]
    res = measure_galaxy(row, e.CUT, band=BAND, reuse_iso=True)
    vals = dict(A_LOW=res["a_bar"], A_INF_PHI=INF.loc[tid, "A_INF_PHI"], A_INF_I=INF.loc[tid, "A_INF_I"], R_B_B=CON.loc[tid, "R_B_B"])
    assert abs(res["a_bar"] - CAT.loc[tid, "A_OBS"]) < 0.01 and abs(res["a_bar"] - INF.loc[tid, "A_LOW"]) < 0.01, tid
    vr = float(row.a_ref)
    print(f"{tid} ({caso}): " + "  ".join(f"{k} {v:.2f}" for k, v in vals.items()) + f"  PSF {res['psf']:.2f}  ref. visual {vr:.2f}")
    img = fits.getdata(e.CUT / f"{tid}_desi_{BAND}.fits").astype(float)
    sky, _, mask, gal = isophotes.sky_and_mask(img); img = img - sky
    x0, y0, ang = res["x0"], res["y0"], res["pa_bar"] + 90
    yy, xx = np.nonzero(gal)
    r, a0, am, bm = fou.polar_modes(img, mask, x0, y0, rmax=np.hypot(xx - x0, yy - y0).max())
    gy, gx = np.mgrid[:img.shape[0], :img.shape[1]]
    ok0 = np.isfinite(a0)
    exc = np.where(mask, np.nan, img - np.interp(np.hypot(gx - x0, gy - y0), r[ok0], a0[ok0]))
    xmax = 1.35 * np.nanmax([v for v in list(vals.values()) + [vr] if np.isfinite(v)]); half = xmax / ps
    for k, im in enumerate((img, exc)):
        rot, cx, cy = e.on_x(np.nan_to_num(im), x0, y0, ang); ax = axs[k, c]
        if k == 0:
            ax.imshow(rot, origin="lower", cmap="gray_r", norm=e.asinh_norm(rot[int(cy - half):int(cy + half), int(cx - half):int(cx + half)]))
        else:
            win = rot[int(cy - half):int(cy + half), int(cx - half):int(cx + half)]; lim = np.nanpercentile(np.abs(win), 98)
            ax.imshow(rot, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        for lab, col, cl, ls, lw in R:
            if np.isfinite(vals[col]):
                ax.add_patch(plt.Circle((cx, cy), vals[col] / ps, fill=False, ec=cl, lw=lw, ls=ls))
        ax.add_patch(plt.Circle((cx, cy), vr / ps, fill=False, ec=e.REF, lw=0.7, ls="--"))
        ax.add_patch(plt.Circle((cx - 0.8 * half, cy - 0.8 * half), res["psf"] / 2 / ps, color="k" if k else "0.3"))
        e.zoom(ax, cx, cy, half)
    axs[0, c].set_title(f"({'abcd'[c]}) {caso}\n{tid}, PSF {res['psf']:.1f}$''$", fontsize=6.5)
    # perfiles
    a, eps, pa = bar.profiles(Table.read(e.CUT / f"{tid}_desi_{BAND}_iso.ecsv"), ps)
    ok = np.isfinite(a0) & np.isfinite(am[:, 1]); rr = r[ok] * ps
    ph = savgol_filter(np.degrees(np.unwrap(2 * np.arctan2(bm[ok, 1], am[ok, 1])) / 2), 10, 2)
    ph = ph - np.interp(res["a_bar"], rr, ph)
    for k, (x, y) in enumerate(((a, median_filter(eps, 3, mode="nearest")), (rr, ph))):
        ax = axs[k + 2, c]
        ax.plot(x, y, color="k", lw=0.8); ax.set_xlim(0, xmax)
        for lab, col, cl, ls, lw in R:
            if np.isfinite(vals[col]):
                ax.axvline(vals[col], color=cl, lw=lw, ls=ls)
        ax.axvline(vr, color=e.REF, lw=0.6, ls="--")
        if k == 1:
            ax.axhspan(-10, 10, color="0.9", lw=0, zorder=0); ax.set_ylim(-60, 60); ax.set_xlabel(r"$a$ o $r$ [$''$]")
        else:
            ax.set_xticklabels([]); ax.set_ylim(0, 1.1 * np.nanmax(eps[a <= xmax]))
axs[0, 0].set_ylabel("imagen"); axs[1, 0].set_ylabel(r"$I - A_0(r)$")
axs[2, 0].set_ylabel(r"$\varepsilon$"); axs[3, 0].set_ylabel(r"$\Delta\varphi_2$ [$^\circ$]")
from matplotlib.lines import Line2D  # noqa: E402
fig.legend([Line2D([], [], color=cl, ls=ls, lw=lw) for _, _, cl, ls, lw in R] + [Line2D([], [], color=e.REF, ls="--", lw=0.7)],
           [lab for lab, *_ in R] + ["referencia visual"], loc="upper center", ncol=5, frameon=False, fontsize=6,
           bbox_to_anchor=(0.5, 1.0))
e.save(fig, "donde")
