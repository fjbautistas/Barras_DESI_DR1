"""Figura: el catálogo vigente frente a Valeria (448, proyectado). (a) semilargo A_EPS frente al de Valeria, r y z;
(b) semiancho B_OBS frente al de Valeria; (c) diferencia r − z del semilargo en unidades de su error combinado,
con la semi-normal esperada si el error fuera exacto."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

import _estilo as e

cat = pd.read_parquet(e.ROOT / "outputs/bars/bars_reference_desi_rz.parquet")
ref = pd.read_parquet(e.ROOT / "outputs/sample/reference_all.parquet")[["TARGETID", "a_ref", "b_ref"]]
d = cat.merge(ref, on="TARGETID")
for b, g in d.groupby("BAND"):
    q = g.A_EPS / g.a_ref
    ok = (q - 1).abs() < 0.2
    print(f"{b}: a < 20 %: {ok.mean():.3f} (limpias {ok[g.BAR_BITS == 0].mean():.3f}, n = {(g.BAR_BITS == 0).sum()}); "
          f"mediana {q.median():.3f}; cortas {(q < 0.8).mean():.3f}, largas {(q > 1.2).mean():.3f}; "
          f"b/b_ref mediana {(g.B_OBS / g.b_ref).median():.2f}")
p = d.pivot(index="TARGETID", columns="BAND", values=["A_EPS", "A_EPS_ERR"])
k = (p.A_EPS.r - p.A_EPS.z).abs() / np.hypot(p.A_EPS_ERR.r, p.A_EPS_ERR.z)
print(f"|r − z| / σ: < 1 en {(k < 1).mean():.2f}, < 2 en {(k < 2).mean():.2f} (gaussiano: 0.68, 0.95)")

e.cm.style(e.W2)
fig, axs = plt.subplots(1, 3, figsize=(e.W2, 0.34 * e.W2), layout="constrained")
for ax, col, refcol, lim, title in ((axs[0], "A_EPS", "a_ref", (1.5, 40), "(a) semilargo"),
                                    (axs[1], "B_OBS", "b_ref", (0.5, 15), "(b) semiancho")):
    for band, c in (("r", "C0"), ("z", "C1")):
        g = d[d.BAND == band]
        ax.plot(g[refcol], g[col], ".", ms=1.8, color=c, alpha=0.6, label=band)
    x = np.array(lim)
    ax.plot(x, x, color="k", lw=0.6)
    if col == "A_EPS":
        ax.fill_between(x, 0.8 * x, 1.2 * x, color="0.85", lw=0)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(lim), ax.set_ylim(lim)
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20) if lim[0] <= t <= lim[1]]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Valeria [$^{\prime\prime}$]")
    ax.set_ylabel(r"este método [$^{\prime\prime}$]")
    ax.legend(fontsize=5, frameon=False, loc="upper left", markerscale=3)
    ax.set_title(title, fontsize=6.5)
c = axs[2]
bins = np.arange(0, 4.01, 0.25)
c.hist(k, bins=bins, density=True, histtype="step", color="k", lw=1, label="448")
x = np.linspace(0, 4, 200)
c.plot(x, np.sqrt(2 / np.pi) * np.exp(-x ** 2 / 2), color="0.5", lw=0.8, ls="--", label="gaussiano")
c.set_xlabel(r"$|a_r - a_z| \,/\, \sqrt{\sigma_r^2 + \sigma_z^2}$")
c.set_ylabel("densidad")
c.legend(fontsize=5, frameon=False)
c.set_title(r"(c) $r$ frente a $z$", fontsize=6.5)
e.save(fig, "validacion")
