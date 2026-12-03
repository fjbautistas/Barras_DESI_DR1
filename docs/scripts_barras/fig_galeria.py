"""Figura: galería del catálogo vigente. 8 de las 448 al azar (semilla 3), banda z: la imagen tal como se
observa, la barra medida (semiejes A_EPS y B_OBS, punteada) y el semilargo de Valeria (círculo a trazos);
arriba de cada una, A_EPS, B_OBS, el PSF y BAR_BITS."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

import _estilo as e
from barras import isophotes

BAND = "z"
cat = pd.read_parquet(e.ROOT / "outputs/bars/bars_reference_desi_rz.parquet")
ref = pd.read_parquet(e.ROOT / "outputs/sample/reference_all.parquet")[["TARGETID", "a_ref"]]
d = cat[cat.BAND == BAND].merge(ref, on="TARGETID").sample(8, random_state=3)
ps = e.pixscale("desi")

e.cm.style(e.W2)
fig, axs = plt.subplots(2, 4, figsize=(e.W2, 0.55 * e.W2), layout="constrained")
t = np.linspace(0, 2 * np.pi, 200)
for ax, row in zip(axs.flat, d.itertuples()):
    img = fits.getdata(e.CUT / f"{row.TARGETID}_desi_{BAND}.fits").astype(float)
    sky, _, _, gal = isophotes.sky_and_mask(img)
    img = img - sky
    x0, y0 = isophotes.galaxy_centre(img, gal)
    ax.imshow(img, origin="lower", cmap="gray_r", norm=e.asinh_norm(img))
    ax.plot(*e.boxy(row.A_EPS / ps, row.B_OBS / ps, row.PA_BAR + 90, x0, y0, c=4), color="C1", lw=1, ls=":")
    ax.plot(x0 + row.a_ref / ps * np.cos(t), y0 + row.a_ref / ps * np.sin(t), color="k", lw=0.6, ls="--")
    e.zoom(ax, x0, y0, 2.2 * max(row.A_EPS, row.a_ref) / ps)
    ax.set_title(f"$a$ = {row.A_EPS:.1f}$''$, $b$ = {row.B_OBS:.1f}$''$\nPSF {row.PSF:.1f}$''$, bits {row.BAR_BITS}",
                 fontsize=5.5)
    print(f"{row.TARGETID}: a = {row.A_EPS:.2f}″ (Valeria {row.a_ref:.2f}″), b = {row.B_OBS:.2f}″, "
          f"PSF {row.PSF:.2f}″, bits {row.BAR_BITS}")
e.save(fig, "galeria")
