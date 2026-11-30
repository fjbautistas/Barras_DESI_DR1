"""Figura (juguete): por qué conviene Z2. Una barra (fase fija) y un brazo (fase que gira) se suman como flechas;
A2 no se suma. (a) las dos flechas y su suma en un radio; (b) A2 de cada componente y de la suma frente al radio:
donde las flechas se oponen, A2 total cae aunque haya mucha estructura."""
import matplotlib.pyplot as plt
import numpy as np

import _estilo as e

r = np.linspace(0.5, 20, 400)
a_bar, phib = 10.0, np.deg2rad(20)
Zb = 0.5 * np.exp(-(r / a_bar) ** 6) * (r / a_bar) ** 1 * np.exp(2j * phib)         # barra: fase fija
amp_s = 0.35 / (1 + np.exp(-(r - a_bar) / 1.0))                                     # brazo: nace en la punta
Zs = amp_s * np.exp(2j * (phib + np.deg2rad(70) + np.log(r / a_bar) / np.tan(np.deg2rad(20))))
Zt = Zb + Zs

e.cm.style(e.W2)
fig, ax = plt.subplots(1, 2, figsize=(e.W2, 0.38 * e.W2), layout="constrained")
i = np.argmin(abs(r - 10.5))
a = ax[0]
for z0, z, col, lab in [(0, Zb[i], e.ISO, "barra"), (Zb[i], Zs[i], e.COMB, "brazo"), (0, Zt[i], "k", "suma")]:
    a.annotate("", xy=(np.real(z0 + z), np.imag(z0 + z)), xytext=(np.real(z0), np.imag(z0)),
               arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    a.plot([], [], color=col, label=lab)
a.axhline(0, color="0.8", lw=0.5), a.axvline(0, color="0.8", lw=0.5)
lim = 0.45
a.set_xlim(-lim, lim), a.set_ylim(-lim, lim), a.set_aspect("equal")
a.set_xlabel(r"$\mathrm{Re}\,Z_2$"), a.set_ylabel(r"$\mathrm{Im}\,Z_2$")
a.legend(fontsize=5, frameon=False, loc="lower left")
a.set_title(rf"(a) en $r = {r[i]:.1f}$: $|Z_b| = {abs(Zb[i]):.2f}$, $|Z_s| = {abs(Zs[i]):.2f}$, $|Z_b+Z_s| = {abs(Zt[i]):.2f}$",
            fontsize=6)
s = ax[1]
s.plot(r, abs(Zb), color=e.ISO, label="barra")
s.plot(r, abs(Zs), color=e.COMB, label="brazo")
s.plot(r, abs(Zt), "k", label=r"medido: $|Z_b + Z_s|$")
s.plot(r, abs(Zb) + abs(Zs), ":", color="0.5", label=r"$|Z_b| + |Z_s|$ (no es lo que se mide)")
s.axvline(a_bar, color=e.REF, ls="--", lw=0.8)
s.set_xlabel("$r$"), s.set_ylabel("$A_2/A_0$")
s.legend(fontsize=5, frameon=False)
s.set_title("(b) las amplitudes no se suman", fontsize=6.5)
print(f"en r = {r[i]:.1f}: |Zb| {abs(Zb[i]):.3f}  |Zs| {abs(Zs[i]):.3f}  |Zb+Zs| {abs(Zt[i]):.3f}")
e.save(fig, "suma")
