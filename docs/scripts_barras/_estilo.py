"""Estilo, rutas y utilidades comunes de las figuras de barras.tex (usa Paper_plots/common.py).

Colores de los métodos (orden azul -> morado -> naranja -> verde):
isofotas azul, barra combinada morado, Fourier naranja, descomposición 2D verde;
la referencia (Valeria, Alonso et al. 2024) en negro a trazos.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, "/Users/frank/Documents/PhD/PhD_tesis/semestre-2026-II/Tesis_III/Paper/Paper_plots")
import common as cm                     # noqa: E402
from legacy import fourier_full         # noqa: E402
from barras import bar, fourier, isophotes  # noqa: E402
from barras.cutout import cutout_paths, pixscale  # noqa: E402
from barras.measure import A_MIN        # noqa: E402
from tools.steps import bar_on_x as on_x, boxy  # noqa: E402,F401

OUT = HERE.parent / "figures_barras"
DATA = ROOT / "data" / "data_barras"  # tablas de las figuras (no van al repo)
CUT = ROOT / "outputs" / "cutouts"
W2 = 6.3                                # ~\textwidth del documento (A4, márgenes 2.5 cm)
ISO, COMB, FOU, DEC = cm.SERIES         # azul, morado, naranja, verde
REF = "k"
EXAMPLE = 39627835815496281             # galaxia ejemplo
A_REF_EXAMPLE = 14.05                   # semilargo de Valeria para el ejemplo [″], solo se dibuja


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print("->", OUT / f"{name}.pdf")


def galaxy(tid, survey="desi"):
    """Imagen sin cielo, máscara, centro, isofotas, perfiles y la barra en ε(a) con A_MIN: el pico de
    barras/bar.py más su PA medio en a_peak/2 ≤ a ≤ a_peak, a_up (ε cae 0.1 o el PA gira 10°) y b = a (1 − ε)."""
    ps = pixscale(survey)
    img = fits.getdata(cutout_paths(CUT, str(tid), survey)["fits"]).astype(float)
    sky, _, mask, gal = isophotes.sky_and_mask(img)
    img = img - sky
    x0, y0 = isophotes.galaxy_centre(img, gal)
    t = Table.read(CUT / f"{tid}_{survey}_r_iso.ecsv")
    a, eps, pa = bar.profiles(t, ps)
    b = bar.bar_from_profile(a, eps, pa, A_MIN)
    i = int(np.flatnonzero(a == b["a_eps_peak"])[0])
    b["pa_bar"] = bar.axis_mean(pa[(a >= max(A_MIN, a[i] / 2)) & (a <= a[i])])
    end = (np.arange(len(a)) > i) & ((eps < eps[i] - 0.1) | (bar.axis_diff(pa, b["pa_bar"]) > 10.0))
    b.update(a_up=a[end][0] if end.any() else np.nan, b_bar=a[i] * (1 - eps[i]))
    return dict(img=img, mask=mask, gal=gal, x0=x0, y0=y0, t=t, a=a, eps=eps, pa=pa, b=b, ps=ps)


def fourier_of(g, rmax_arcsec=40.0):
    """Modos y, con el método previo (legacy), largo y ancho de Fourier y ancho combinado [px]."""
    ps, shape = g["ps"], g["img"].shape
    r, a0, am, bm = fourier.polar_modes(g["img"], g["mask"], g["x0"], g["y0"], rmax=rmax_arcsec / ps)
    fb = fourier_full.bar_length(r, a0, am, bm, r_min=A_MIN / ps)
    w = fourier_full.bar_width(shape, g["x0"], g["y0"], r, am, bm, fb["a_phase"], fb["phi2_bar"])
    wc = fourier_full.bar_width(shape, g["x0"], g["y0"], r, am, bm, g["b"]["a_eps_peak"] / ps, g["b"]["pa_bar"])
    return dict(r=r, a0=a0, am=am, bm=bm, fb=fb, w=w, wc=wc)


def asinh_norm(img, pct=99.8, soft=0.03):
    return ImageNormalize(img, interval=PercentileInterval(pct), stretch=AsinhStretch(soft))


def zoom(ax, x0, y0, half_px):
    ax.set_xlim(x0 - half_px, x0 + half_px), ax.set_ylim(y0 - half_px, y0 + half_px)
    ax.set_xticks([]), ax.set_yticks([])
