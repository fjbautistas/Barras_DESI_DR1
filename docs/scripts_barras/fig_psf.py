"""Figura: qué le hace el PSF al ancho. (a) Corte de juguete de una barra plana (escalón) antes y después de
convolucionar con un PSF gaussiano; (b) ancho observado frente al verdadero, en unidades del PSF, para una barra
plana y una gaussiana, con la resta en cuadratura; (c) W_obs/PSF en las 448 (catálogo vigente, r y z)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _estilo as e

x = np.linspace(-8, 8, 4001)  # en unidades del FWHM del PSF
dx = x[1] - x[0]
psf = np.exp(-0.5 * (x / (1 / 2.355)) ** 2)
psf /= psf.sum()


def fwhm(p):
    above = x[p >= p.max() / 2]
    return above[-1] - above[0]


def observed(w, shape):
    bar = (np.abs(x) <= w / 2).astype(float) if shape == "plana" else np.exp(-0.5 * (x / (w / 2.355)) ** 2)
    return bar, np.convolve(bar, psf, mode="same")


w_true = np.linspace(0.05, 4, 80)
obs = {s: np.array([fwhm(observed(w, s)[1]) for w in w_true]) for s in ("plana", "gaussiana")}
for s in obs:
    corr = np.sqrt(np.clip(obs[s] ** 2 - 1, 0, None))
    near = (obs[s] > 1.2) & (obs[s] < 1.8)
    print(f"{s}: W_obs/PSF = 1.7 ↔ W_verdadero/PSF = {np.interp(1.7, obs[s], w_true):.2f}; "
          f"cuadratura en 1.2–1.8 PSF: error {np.percentile((corr / w_true - 1)[near] * 100, [0, 100]).round(0)} %")

cat = pd.read_parquet(e.ROOT / "outputs/bars/bars_reference_desi_rz.parquet")
cat["ratio"] = 2 * cat.B_OBS / cat.PSF
for b, d in cat.groupby("BAND"):
    print(f"{b}: W_obs/PSF mediana {d.ratio.median():.2f}, ≥ 2.5: {(d.ratio >= 2.5).mean() * 100:.0f} %")

e.cm.style(e.W2)
fig, axs = plt.subplots(1, 3, figsize=(e.W2, 0.32 * e.W2), layout="constrained")
a = axs[0]
bar, conv = observed(1.0, "plana")
a.plot(x, bar, color="0.6", lw=0.9, label="barra, $W = 1$ PSF")
a.plot(x, conv / conv.max(), color=e.COMB, lw=1, label="observada")
a.plot(x, psf / psf.max(), color="k", lw=0.8, ls="--", label="PSF")
a.axhline(0.5, color="0.7", lw=0.5, ls=":")
a.set_xlim(-2, 2)
a.set_xlabel("distancia / FWHM del PSF")
a.set_ylabel("brillo (normalizado)")
a.legend(fontsize=5, frameon=False, loc="upper right")
a.set_title(f"(a) $W_{{\\rm obs}} = {fwhm(conv):.2f}$ PSF", fontsize=6.5)

b = axs[1]
for s, ls in (("plana", "-"), ("gaussiana", "--")):
    b.plot(w_true, obs[s], color=e.COMB, lw=1, ls=ls, label=f"barra {s}")
b.plot(w_true, np.hypot(w_true, 1), color="0.5", lw=0.8, ls=":", label=r"$\sqrt{W^2 + {\rm PSF}^2}$")
b.plot([0, 4], [0, 4], color="k", lw=0.5)
b.axhspan(0, 2.5, color="0.92", lw=0)
b.set_xlim(0, 4), b.set_ylim(0, 4.5)
b.set_xlabel(r"$W$ verdadero / PSF")
b.set_ylabel(r"$W_{\rm obs}$ / PSF")
b.legend(fontsize=5, frameon=False, loc="upper left")
b.set_title("(b) observado frente a verdadero", fontsize=6.5)

c = axs[2]
bins = np.arange(0.5, 5.01, 0.25)
for band, col in (("r", "C0"), ("z", "C1")):
    c.hist(cat.loc[cat.BAND == band, "ratio"], bins=bins, histtype="step", color=col, lw=1, label=band)
c.axvline(2.5, color="k", lw=0.6, ls=":")
c.set_xlabel(r"$W_{\rm obs}$ / PSF")
c.set_ylabel("galaxias")
c.legend(fontsize=5, frameon=False)
c.set_title("(c) las 448", fontsize=6.5)
e.save(fig, "psf")
