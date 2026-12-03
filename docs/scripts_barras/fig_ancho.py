"""Figura: el ancho en la galaxia ejemplo (banda r), con el código vigente (barras/).
(a) imagen con la barra sobre x; (b) imagen menos A0(r), con los cuatro cortes (±0.5a, ±0.75a) y la barra medida;
(c) perfil de cada corte normalizado a su pico, con la mitad del máximo, y un PSF gaussiano de referencia."""
import json

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

import _estilo as e
from barras import fourier, isophotes
from barras.measure import measure_image

BAND = "r"
img = fits.getdata(e.CUT / f"{e.EXAMPLE}_desi_{BAND}.fits").astype(float)
psf = json.loads((e.CUT / f"{e.EXAMPLE}_desi_psf.json").read_text())[BAND]
ps = e.pixscale("desi")
res = measure_image(img, ps, z=0.0394, iso_path=e.CUT / f"{e.EXAMPLE}_desi_{BAND}_iso.ecsv", reuse_iso=True, psf=psf)

sky, _, mask, galaxy = isophotes.sky_and_mask(img)
img = img - sky
x0, y0 = res["x0"], res["y0"]
yy, xx = np.nonzero(galaxy)
r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=np.hypot(xx - x0, yy - y0).max())
ang = res["pa_bar"] + 90                     # ángulo de la barra en la imagen, desde +x
a_px, b_px = res["a_bar"] / ps, res["b_bar"] / ps
print(f"a = {res['a_bar']:.2f}″  b = {res['b_bar']:.2f}″  W = {2 * res['b_bar']:.2f}″  PSF = {psf:.2f}″  "
      f"W/PSF = {2 * res['b_bar'] / psf:.2f}")

# imagen menos A0 en toda la grilla, y los perfiles de los cortes como en fourier.bar_width
gy, gx = np.mgrid[:img.shape[0], :img.shape[1]]
resid = fourier.residual(np.where(mask, np.nan, img), gx.ravel(), gy.ravel(), x0, y0, r, a0).reshape(img.shape)
t = np.deg2rad(ang)
v = np.arange(-int(a_px), int(a_px) + 1)
cuts = []
for f in (0.5, 0.75):
    for s in (-1, 1):
        u = s * f * a_px + np.arange(-2, 3)[:, None]
        x, y = x0 + u * np.cos(t) - v * np.sin(t), y0 + u * np.sin(t) + v * np.cos(t)
        prof = np.nanmean(fourier.residual(np.where(mask, np.nan, img), x, y, x0, y0, r, a0), 0)
        cuts.append((s * f, prof, fourier._fwhm(prof, int(a_px)) * ps))
print("FWHM de cada corte [″]:", ", ".join(f"{k:+.2f}a: {w:.2f}" for k, _, w in cuts))

e.cm.style(e.W2)
fig, axs = plt.subplots(1, 3, figsize=(e.W2, 0.36 * e.W2), layout="constrained",
                        gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
half = 1.6 * a_px
for ax, im, title in ((axs[0], img, "(a) imagen"), (axs[1], resid, r"(b) imagen $-\ A_0(r)$")):
    rot, cx, cy = e.on_x(im, x0, y0, ang)
    if im is img:
        ax.imshow(rot, origin="lower", cmap="gray_r", norm=e.asinh_norm(img))
    else:
        lim = np.nanpercentile(np.abs(rot), 99.5)
        ax.imshow(rot, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        for k, _, _ in cuts:
            ax.axvspan(cx + k * a_px - 2, cx + k * a_px + 2, ymin=0.2, ymax=0.8, color="k", alpha=0.25, lw=0)
    ax.plot(*e.boxy(a_px, b_px, 0, cx, cy, c=4), color=e.COMB, lw=1, ls=":")
    e.zoom(ax, cx, cy, half)
    ax.set_title(title, fontsize=6.5)

c = axs[2]
vs = v * ps
for (k, prof, w), col in zip(cuts, ["0.75", "0.45", "0.6", "0.3"]):
    c.plot(vs, prof / np.nanmax(prof[len(v) // 2 - 3:len(v) // 2 + 4]), color=col, lw=0.8, label=f"${k:+.2f}\\,a$: {w:.1f}$''$")
c.plot(vs, np.exp(-0.5 * (vs / (psf / 2.355)) ** 2), color="k", lw=0.8, ls="--", label=f"PSF {psf:.1f}$''$")
c.axhline(0.5, color=e.COMB, lw=0.6, ls=":")
c.axvspan(-res["b_bar"], res["b_bar"], color=e.COMB, alpha=0.12, lw=0)
c.set_xlim(-2.5 * res["b_bar"] - psf, 2.5 * res["b_bar"] + psf)
c.set_ylim(-0.3, 1.15)
c.set_xlabel(r"distancia a través de la barra [$^{\prime\prime}$]")
c.set_ylabel("brillo / pico")
c.legend(fontsize=5, frameon=False, loc="upper right")
c.set_title(f"(c) cortes; $W = 2b = {2 * res['b_bar']:.1f}''$", fontsize=6.5)
e.save(fig, "ancho")
