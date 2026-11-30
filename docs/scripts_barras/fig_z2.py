"""Figura: el coeficiente complejo Z2 = (a2 + i b2)/A0 = (A2/A0) e^{2iφ2} en la galaxia ejemplo (banda r).
(a) camino de Z2(r) en el plano complejo, coloreado por el radio (la barra es un tramo recto; los brazos giran);
(b) A2/A0 y su proyección sobre la fase de la barra, A2∥ = Re[Z2 e^{-2iφb}];
(c) giro de la fase, φ2 − φb, con la banda de ±0.1 rad del tope de fase."""
import matplotlib.pyplot as plt
import numpy as np

import _estilo as e

g = e.galaxy(e.EXAMPLE)
f = e.fourier_of(g)
ps, fb = g["ps"], f["fb"]
r = f["r"] * ps
Z = (f["am"][:, 1] + 1j * f["bm"][:, 1]) / f["a0"]          # m = 2
ok = np.isfinite(Z) & (r <= 30)
r, Z = r[ok], Z[ok]
phib = np.deg2rad(fb["phi2_bar"])                            # fase de la barra en el pico de A2 [rad]
par = (Z * np.exp(-2j * phib)).real
dphi = np.rad2deg(np.angle(Z * np.exp(-2j * phib)) / 2)
print(f"φb = {fb['phi2_bar']:.1f}°  pico A2/A0 en r = {fb['r_a2_max'] * ps:.2f}″  a_fase = {fb['a_phase'] * ps:.2f}″")
for R in (8, 12, 15, 20, 25):
    i = np.argmin(abs(r - R))
    print(f"r = {R}″: A2 = {abs(Z[i]):.2f}  A2∥ = {par[i]:.2f}  φ2−φb = {dphi[i]:.1f}°")

e.cm.style(e.W2)
fig, ax = plt.subplots(1, 3, figsize=(e.W2, 0.36 * e.W2), layout="constrained")
a = ax[0]
sc = a.scatter(Z.real, Z.imag, c=r, s=3, cmap="viridis")
a.plot(Z.real, Z.imag, color="0.7", lw=0.4, zorder=0)
a.axhline(0, color="0.8", lw=0.5), a.axvline(0, color="0.8", lw=0.5)
L = 1.1 * np.abs(Z).max()
a.plot([0, L * np.cos(2 * phib)], [0, L * np.sin(2 * phib)], "--", color=e.FOU, lw=0.8, label=r"dirección $2\varphi_b$")
a.set_aspect("equal"), a.set_xlabel(r"$\mathrm{Re}\,Z_2 = a_2/A_0$"), a.set_ylabel(r"$\mathrm{Im}\,Z_2 = b_2/A_0$")
a.legend(fontsize=5, frameon=False, loc="upper right")
fig.colorbar(sc, ax=a, label=r"$r$ [$^{\prime\prime}$]", shrink=0.8)
a.set_title("(a) $Z_2(r)$ en el plano complejo", fontsize=6.5)

for s in ax[1:]:
    s.axvline(e.A_REF_EXAMPLE, color=e.REF, ls="--", lw=0.8)
    s.axvline(fb["a_phase"] * ps, color=e.FOU, lw=0.8)
    s.set_xlabel(r"$r$ [$^{\prime\prime}$]")
ax[1].plot(r, np.abs(Z), color="0.4", lw=0.9, label=r"$A_2/A_0 = |Z_2|$")
ax[1].plot(r, par, color=e.FOU, lw=1.1, label=r"$A_2^{\parallel}$")
ax[1].axhline(0, color="0.8", lw=0.5)
ax[1].legend(fontsize=5, frameon=False)
ax[1].set_title(r"(b) fuerza y fuerza alineada", fontsize=6.5)
ax[2].plot(r, dphi, ".", ms=1.5, color=e.FOU)
ax[2].axhspan(-np.rad2deg(0.1), np.rad2deg(0.1), color=e.FOU, alpha=0.15, lw=0)
ax[2].set_ylim(-90, 90), ax[2].set_ylabel(r"$\varphi_2 - \varphi_b$ [$^\circ$]")
ax[2].set_title("(c) giro de la fase", fontsize=6.5)
e.save(fig, "z2")
