"""
Draw the bar of catalogue galaxies on their Legacy Survey DR10 images, band r: colour image, r image with ±A_EPS
and ±A_EVEN along PA_BAR, and the even Fourier modes (m = 2, 4, 6) relative to the ring mean A0.

    python show_galaxy.py --catalog bars_vale_desi_rz_kpc.csv --targetid 39627694467454179
    python show_galaxy.py --catalog bars_vale_desi_rz_kpc.csv --random 5 --seed 1

Self-contained (numpy, scipy, astropy, matplotlib). Nothing is measured: lengths, PA and bits are read from the
catalogue row of band r and drawn about the centre of the cutout (the DESI position). One PNG per galaxy in
show_galaxy/; the cutouts are downloaded once to show_galaxy/cutouts/.
"""
import argparse
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.cosmology import Planck18  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.stats import sigma_clipped_stats  # noqa: E402
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval  # noqa: E402
from scipy.ndimage import center_of_mass, map_coordinates  # noqa: E402

VIEWER = "https://www.legacysurvey.org/viewer"
PS = 0.262  # arcsec / px, DR10
BITS = {1: "phase cut", 2: "multi peak", 4: "inclined", 8: "r≠z", 16: "no bar", 32: "off centre",
        64: "a_even far", 128: "unresolved", 256: "second search"}
EPS, EVEN = "#08519C", "#E6550D"


def cutouts(ra, dec, size, out, name):
    """r-band FITS and grz JPG of the same field."""
    out.mkdir(parents=True, exist_ok=True)
    base = f"ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&pixscale={PS}&size={size}"
    paths = {"fits": out / f"{name}_r.fits", "jpg": out / f"{name}.jpg"}
    for kind, url in (("fits", f"{VIEWER}/fits-cutout?{base}&bands=r"), ("jpg", f"{VIEWER}/jpeg-cutout?{base}")):
        if not paths[kind].exists():
            paths[kind].write_bytes(urlopen(url, timeout=120).read())
    return paths


def centre(img):
    """Light barycentre in a 5 px box around the brightest pixel within 10 px of the cutout centre."""
    c = (np.array(img.shape) - 1) / 2
    y, x = np.indices(img.shape)
    near = np.where(np.hypot(x - c[1], y - c[0]) <= 10, img, -np.inf)
    j, i = np.unravel_index(np.argmax(near), img.shape)
    box = np.clip(img[j - 2:j + 3, i - 2:i + 3], 0, None)
    dy, dx = center_of_mass(box)
    return i - 2 + dx, j - 2 + dy


def even_map(img, x0, y0, rmax, n_phi=360):
    """(m = 2, 4, 6 light) / A0 on the image grid, from a Fourier fit on circles of radius 1…rmax px."""
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    r = np.arange(1, int(rmax) + 1)
    ring = map_coordinates(img, [y0 + r[:, None] * np.sin(phi), x0 + r[:, None] * np.cos(phi)], order=1)
    f = np.fft.rfft(ring, axis=1) / n_phi  # f[:, m] = (a_m − i b_m) / 2, f[:, 0] = A0
    y, x = np.indices(img.shape)
    rr, th = np.hypot(x - x0, y - y0), np.arctan2(y - y0, x - x0)
    k = np.clip(np.round(rr).astype(int) - 1, 0, len(r) - 1)
    ev = sum(2 * (f[k, m].real * np.cos(m * th) - f[k, m].imag * np.sin(m * th)) for m in (2, 4, 6))
    return np.where(rr <= r[-1], ev / f[k, 0].real, np.nan)


def draw(row, paths, out):
    img = fits.getdata(paths["fits"]).astype(float)
    img -= sigma_clipped_stats(img)[1]
    n = img.shape[0]
    x0, y0 = centre(img)
    scale = Planck18.kpc_proper_per_arcmin(row.Z).value / 60  # kpc / arcsec
    px = lambda col: getattr(row, col) / scale / PS  # kpc -> px
    half = min(max(6.0, 1.6 * row.R90_KPC / scale) / PS, n / 2 - 1) if np.isfinite(row.R90_KPC) else n / 4
    theta = np.radians(row.PA_BAR + 90)  # PA north through east -> angle from +x in the image (north up)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    ax[0].imshow(mpimg.imread(paths["jpg"]), origin="upper")
    ax[0].set_xlim(x0 - half, x0 + half), ax[0].set_ylim(n - 1 - y0 + half, n - 1 - y0 - half)
    ax[0].set_title("Legacy DR10 grz")
    norm = ImageNormalize(img, interval=PercentileInterval(99.8), stretch=AsinhStretch(0.03))
    ax[1].imshow(img, origin="lower", cmap="gray_r", norm=norm)
    ax[1].set_title("r")
    ax[2].imshow(even_map(img, x0, y0, min(2 * half, n / 2 - 2)), origin="lower", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax[2].set_title(r"even modes $m = 2, 4, 6$ / $A_0$")
    for a in ax[1:]:
        a.set_xlim(x0 - half, x0 + half), a.set_ylim(y0 - half, y0 + half)
        for col, kw in (("A_EPS_KPC", dict(color=EPS, lw=4, solid_capstyle="butt", label=r"$\pm a_\varepsilon$")),
                        ("A_EVEN_KPC", dict(color=EVEN, lw=1.3, ls="--", label=r"$\pm a_{\rm even}$"))):
            if np.isfinite(getattr(row, col)):
                u = px(col) * np.array([np.cos(theta), np.sin(theta)])
                a.plot([x0 - u[0], x0 + u[0]], [y0 - u[1], y0 + u[1]], **kw)
        a.add_patch(plt.Circle((x0 - 0.8 * half, y0 - 0.8 * half), px("PSF_KPC") / 2, fill=False, color="k", lw=0.8))
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    if np.isfinite(row.A_EPS_KPC):
        ax[2].legend(loc="upper right", fontsize=8, framealpha=0.8)

    val = lambda v, e: "—" if not np.isfinite(v) else f"{v:.2f}" + (f" ± {e:.2f}" if np.isfinite(e) else "") + " kpc"
    flags = ", ".join(f"{b} {s}" for b, s in BITS.items() if int(row.BAR_BITS) & b) or "0 clean"
    fig.suptitle(f"{row.TARGETID}   z = {row.Z:.4f}   PSF = {row.PSF_KPC:.2f} kpc\n"
                 f"a_eps = {val(row.A_EPS_KPC, row.A_EPS_ERR_KPC)}   a_even = {val(row.A_EVEN_KPC, row.A_EVEN_ERR_KPC)}"
                 f"   PA = {row.PA_BAR:.0f}°   bits: {flags}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / f"{row.TARGETID}.png", dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    p.add_argument("--catalog", required=True, help="the catalogue CSV (bars_vale_desi_rz_kpc.csv)")
    p.add_argument("--targetid", type=int, nargs="+", help="galaxies to show")
    p.add_argument("--random", type=int, default=0, help="or this many at random")
    p.add_argument("--seed", type=int, default=None, help="seed of --random, to repeat a draw")
    p.add_argument("--out", default="show_galaxy", help="folder for the PNGs")
    args = p.parse_args()
    if not args.targetid and not args.random:
        p.error("give --targetid or --random")
    cat = pd.read_csv(args.catalog).query("BAND == 'r'").set_index("TARGETID")
    if args.targetid:
        missing = sorted(set(args.targetid) - set(cat.index))
        if missing:
            raise SystemExit(f"not in the catalogue (band r): {missing}")
        cat = cat.loc[args.targetid]
    else:
        cat = cat.sample(args.random, random_state=args.seed)
    out = Path(args.out)
    for row in cat.reset_index().itertuples():
        r50 = row.R50_KPC / (Planck18.kpc_proper_per_arcmin(row.Z).value / 60)
        size = int(np.clip(round(8 * np.nan_to_num(r50, nan=4.0) / PS), 128, 1024))
        try:
            draw(row, cutouts(row.RA, row.DEC, size, out / "cutouts", row.TARGETID), out)
            print(f"{row.TARGETID} -> {out / f'{row.TARGETID}.png'}")
        except Exception as err:  # noqa: BLE001  one bad galaxy should not stop the rest
            print(f"{row.TARGETID}: failed ({err})")


if __name__ == "__main__":
    main()
