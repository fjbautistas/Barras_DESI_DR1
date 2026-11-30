"""Figura: las definiciones del largo en la galaxia ejemplo (banda r). (a) imagen con un círculo por definición;
(b) ε(a) y (c) I_b/I_ib(r) con cada radio marcado. Valores de las tablas de comparación (notebooks/comparacion_largo)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

import _estilo as e

T = e.ROOT / "notebooks" / "comparacion_largo" / "tablas"
c = pd.read_parquet(T / "candidatos.parquet").query("TARGETID == @e.EXAMPLE and band == 'r'").iloc[0]
cu = pd.read_parquet(T / "cuomo_alt_98.parquet").loc[e.EXAMPLE]
D = {r"$a_\varepsilon$ (primer pico de $\varepsilon$)": (c.a_iso, e.ISO, "-", 0.9),
     r"$r_\phi$ (fin de fase)": (c.r_phi, e.FOU, "-", 2.2),
     r"emax\_fase $=\min(a_\varepsilon, r_\phi)$": (c.iso_cap, e.COMB, ":", 1.1),
     r"$R_{I_b/I_{ib}}$ (Cuomo, deproyectado)": (cu.cuomo_r, e.DEC, "-", 0.9),
     "Valeria": (c.a_ref, e.REF, "--", 0.9)}
for k, (v, *_) in D.items():
    print(f"{k}: {v:.2f}″")

g = e.galaxy(e.EXAMPLE)
f = e.fourier_of(g)
ps, img, x0, y0 = g["ps"], g["img"], g["x0"], g["y0"]
i2, i4, i6 = (np.hypot(f["am"][:, m - 1], f["bm"][:, m - 1]) for m in (2, 4, 6))
ratio = (f["a0"] + i2 + i4 + i6) / (f["a0"] - i2 + i4 - i6)

e.cm.style(e.W2)
fig, ax = plt.subplots(1, 3, figsize=(e.W2, 0.36 * e.W2), layout="constrained")
ax[0].imshow(img, origin="lower", cmap="gray_r", norm=e.asinh_norm(img))
for v, col, ls, lw in D.values():
    ax[0].add_patch(Circle((x0, y0), v / ps, fill=False, color=col, ls=ls, lw=lw))
e.zoom(ax[0], x0, y0, 24 / ps)
ax[0].set_title("(a) un círculo por definición", fontsize=6.5)
ax[1].plot(g["a"], g["eps"], color="0.3", lw=0.9)
ax[1].set_ylabel(r"$\varepsilon$")
ax[2].plot(f["r"] * ps, ratio, color="0.3", lw=0.9)
ax[2].set_ylabel(r"$I_b/I_{ib}$ (en círculos del cielo)")
for s, t in zip(ax[1:], [r"(b) elipticidad", r"(c) cociente barra/interbarra"]):
    for k, (v, col, ls, lw) in D.items():
        s.axvline(v, color=col, ls=ls, lw=lw, label=k)
    s.set_xlim(0, 30), s.set_xlabel(r"$a$, $r$ [$^{\prime\prime}$]"), s.set_title(t, fontsize=6.5)
h, l = ax[1].get_legend_handles_labels()
fig.legend(h, l, fontsize=5, frameon=False, loc="outside lower center", ncol=3)
e.save(fig, "largos")
