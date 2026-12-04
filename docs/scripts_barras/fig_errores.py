"""Figura: cómo se calcula el error de a_eps y a_even (barras/errors.py), en tres paneles.

(a), (b) Banco de inyecciones: log10(medida / R_true) contra x = R_true / PSF para cada barra sintética; por bin,
mediana (sesgo, no se resta) y ±σ_banco. Una galaxia real (-4597, r y z) se ubica en x̂ = 1.233 a_eps / PSF y
lee σ_banco de su bin. Debajo de x = 2 no se da error (bit 128).
(c) Repetibilidad: Δ = log10(a_r / a_z) en las 448 de referencia (sin bit 64 ni a_eps/PSF < 2.5 en ninguna banda);
σ_rep por banda = p68(|Δ − mediana|) / √2.
Valeria no entra.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _estilo as e
from barras import errors

cm, ROOT = e.cm, e.ROOT
EPS, EVEN = cm.PAIR_LINE, cm.PHOT
EXAMPLE = -4597

bank = (pd.read_parquet(ROOT / "private/Bayes_method/banco/banco_rep8.parquet")
        .query("kind == 'barra'").dropna(subset=["R_obs", "R_true", "A_LOW"]))
bank = bank.assign(x=bank.R_true / bank.psf, a_even=np.log10(bank.R_obs / bank.R_true),
                   a_eps=np.log10(bank.A_LOW / bank.R_true))
cat = pd.read_parquet(ROOT / "outputs/bars/bars_reference_desi_rz.parquet")
ex = cat[cat.TARGETID == EXAMPLE].set_index("BAND")

cm.style(6.3)
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.32))
YLIM = (-0.32, 0.32)
edges = errors.X_EDGES

for ax, key, col, name in ((axes[0], "a_even", EVEN, r"a_{\rm even}"), (axes[1], "a_eps", EPS, r"a_\varepsilon")):
    y = bank[key].clip(*YLIM)
    out = (bank[key] < YLIM[0]) | (bank[key] > YLIM[1])
    ax.scatter(bank.x[~out], y[~out], s=1.5, c=cm.OTHER, lw=0, rasterized=True)
    ax.scatter(bank.x[out], y[out], s=4, c=cm.OTHER, marker="^" if key == "a_even" else "v", lw=0)
    mu, sig = errors.BIAS[key], errors.SIGMA_BANK[key]
    for lo, hi, m, s in zip(edges[:-1], edges[1:], mu, sig):
        ax.fill_between([lo, hi], m - s, m + s, color=col, alpha=0.35, lw=0)
        ax.plot([lo, hi], [m, m], color=col, lw=1.0)
    ax.axvspan(0.8, errors.X_MIN, color="0.92", lw=0, zorder=0)
    ax.text(1.4, 0.0, "sin error (bit 128)", ha="center", va="center", rotation=90, fontsize=5.5, bbox=dict(fc="0.92", ec="none", pad=0.5))
    ax.axhline(0, color="k", lw=0.4, ls=":")
    for band, ls in (("r", "-"), ("z", "--")):
        xh = float(errors.x_hat(ex.loc[band, "A_EPS"], ex.loc[band, "PSF"]))
        s_tot = float(errors.log_error(key, ex.loc[band, "A_EPS"], ex.loc[band, "PSF"]))
        ax.axvline(xh, color="k", lw=0.6, ls=ls)
        ax.text(xh - 0.08, YLIM[1] - 0.02, rf"$\hat x_{band}$: $\sigma={100 * np.log(10) * s_tot:.1f}\%$",
                fontsize=5.5, va="top", ha="right", rotation=90)
    ax.set(xlim=(0.8, 8), ylim=YLIM, xlabel=r"$x = R_{\rm true}/\mathrm{PSF}$",
           ylabel=rf"$\log_{{10}}({name}/R_{{\rm true}})$")

ok = ~((cat.BAR_BITS & 64) > 0) & (cat.A_EPS / cat.PSF >= 2.5)
w = cat.assign(ok=ok).pivot_table(index="TARGETID", columns="BAND", values=["A_EPS", "A_EVEN", "ok"])
good = w.ok.r.astype(bool) & w.ok.z.astype(bool)
bins = np.linspace(-0.15, 0.15, 16)
for col_name, col, name, ls in (("A_EPS", EPS, r"a_\varepsilon", "-"), ("A_EVEN", EVEN, r"a_{\rm even}", "-")):
    v = w[col_name][good].dropna()
    d = np.log10(v.r / v.z)
    s_rep = np.percentile(np.abs(d - d.median()), 68.27) / np.sqrt(2)
    axes[2].hist(d.clip(bins[0], bins[-1]), bins, histtype="step", color=col, lw=1.0,
                 label=rf"${name}$: $\sigma_{{\rm rep}}={s_rep:.3f}$ dex")
axes[2].set(xlabel=r"$\Delta=\log_{10}(a_r/a_z)$", ylabel="galaxias", xlim=(bins[0], bins[-1]))
axes[2].set_ylim(top=axes[2].get_ylim()[1] * 1.45)
axes[2].legend(loc="upper left", fontsize=5.5, frameon=False, handlelength=1.2)

for ax, lab in zip(axes, "abc"):
    ax.text(0.97, 0.03, f"({lab})", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
e.save(fig, "errores")
