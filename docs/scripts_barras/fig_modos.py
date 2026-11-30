"""Figura esquemática: por qué una barra (forma de caja) tiene modos A4 y A6 y un óvalo suave no.
Modelos de juguete (disco exponencial + barra súper-elipse o + óvalo gaussiano); el círculo de r = 0.51
evita que el escalón cubra justo 1/3 del período, que anula m = 6 por casualidad."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import map_coordinates

import _estilo as e

cm = e.cm
W = e.W2
cm.style(W, box=False)
n, L = 401, 1.6
x = np.linspace(-L, L, n); X, Y = np.meshgrid(x, x)
disco = np.exp(-np.hypot(X, Y) / 0.6)
s = np.abs(X / 1.0) ** 6 + np.abs(Y / 0.3) ** 6                       # súper-elipse: caja
barra = disco + 1.2 / (1 + np.exp((s ** (1 / 6) - 1) / 0.04))
ovalo = disco + 1.2 * np.exp(-0.5 * ((X / 0.55) ** 2 + (Y / 0.3) ** 2))
r0 = 0.51
th = np.linspace(0, 2 * np.pi, 720, endpoint=False)


def perfil(img):
    i = (r0 * np.sin(th) + L) / (2 * L) * (n - 1); j = (r0 * np.cos(th) + L) / (2 * L) * (n - 1)
    I = map_coordinates(img, [i, j], order=1)
    return I / I.mean()


def fourier(I, mmax):
    c = np.fft.rfft(I) / len(I)
    out = np.full_like(I, c[0].real)
    for m in range(1, mmax + 1):
        out += 2 * (c[m] * np.exp(1j * m * th)).real
    return out, 2 * np.abs(c) / c[0].real


fig = plt.figure(figsize=(W, 0.36 * W))
gs = fig.add_gridspec(2, 3, width_ratios=[0.55, 1.6, 0.8], wspace=0.35, hspace=0.25)
cols = {2: cm.PAIR_LINE, 4: cm.PARTITION, 6: cm.PHOT}
ymax = 1.15 * fourier(perfil(barra), 6)[1][2]
for k, (img, nom) in enumerate([(barra, r"Barra (caja)"), (ovalo, r"\'Ovalo suave")]):
    ax = fig.add_subplot(gs[k, 0])
    ax.imshow(np.log10(img), cmap="Greys", origin="lower", extent=[-L, L, -L, L])
    ax.add_patch(Circle((0, 0), r0, fill=False, color=cm.LIMIT, ls="--", lw=0.8))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(nom, pad=2)

    I = perfil(img)
    ax = fig.add_subplot(gs[k, 1])
    ax.plot(np.rad2deg(th), I, color="k", lw=1.6, label=r"brillo sobre el c\'irculo")
    for m, ls in zip((2, 4, 6), ("-", "--", ":")):
        ax.plot(np.rad2deg(th), fourier(I, m)[0], color=cols[m], ls=ls, lw=0.9, label=rf"suma hasta $m={m}$")
    ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 90))
    ax.set_ylabel(r"$I(\theta)/\langle I\rangle$")
    if k == 1:
        ax.set_xlabel(r"\'angulo $\theta$ sobre el c\'irculo [$^\circ$]")
    else:
        ax.set_xticklabels([]); ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.42))

    A = fourier(I, 6)[1]
    ax = fig.add_subplot(gs[k, 2])
    ax.bar(range(3), [A[m] for m in (2, 4, 6)], color=[cols[m] for m in (2, 4, 6)], width=0.6)
    for i, m in enumerate((4, 6), 1):
        ax.text(i, A[m] + 0.02, rf"${A[m] / A[2]:.2f}\,A_2$", ha="center", va="bottom")
    ax.set_xticks(range(3)); ax.set_xticklabels([rf"$A_{m}/A_0$" for m in (2, 4, 6)])
    ax.set_ylim(0, ymax)

fig.savefig(e.OUT / "modos.pdf", bbox_inches="tight")
print("->", e.OUT / "modos.pdf")
