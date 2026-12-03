"""
Figures of each step of the method (notebooks/01_Barra_ejemplo.ipynb), and the
two drawing helpers shared with plot_gallery.py: boxy (the drawn bar) and
bar_on_x (the image rotated with the bar on x).

No colours are fixed here: they come from the active cycle ("C0" = band r,
"C1" = band z, "C2" = phase end) and fonts from rcParams, so a style set
before plotting (plt.style.use, or a paper style) applies to every figure.
Lines have width 1.
Lines: dotted = ε peak, dash-dot = phase end, solid = bar, black dashed = visual reference.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.ndimage import map_coordinates, rotate

from barras import bar, fourier, isophotes

CMAP = "gray_r"
BAND = {"r": "C0", "z": "C1"}  # first two colours of the active style, the same in every figure
REF = dict(color="k", ls="--", lw=1)  # visual reference, the same in every figure
ARCSEC = r"$^{\prime\prime}$"  # ″ that also works with usetex


def _show(ax, img, x0, y0, half, cmap=CMAP):
    norm = ImageNormalize(img, interval=PercentileInterval(99.8), stretch=AsinhStretch(0.03))
    ax.imshow(img, origin="lower", cmap=cmap, norm=norm)
    ax.set_xlim(x0 - half, x0 + half), ax.set_ylim(y0 - half, y0 + half)
    ax.set_xticks([]), ax.set_yticks([])


def boxy(a, b, angle_deg, x0, y0, c=3.0, n=300):
    """Outline |x/a|^c + |y/b|^c = 1 rotated by angle_deg (from +x, CCW): the drawn bar."""
    t = np.linspace(0, 2 * np.pi, n)
    x = a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / c)
    y = b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / c)
    p = np.deg2rad(angle_deg)
    return x0 + x * np.cos(p) - y * np.sin(p), y0 + x * np.sin(p) + y * np.cos(p)


def bar_on_x(img, x0, y0, angle_deg):
    """Image moved to the centre (x0, y0) and rotated so that angle_deg (from +x) lies on +x.

    ndimage.rotate turns counter-clockwise in (row, col), i.e. clockwise as
    shown with origin="lower", so +angle_deg brings that direction to +x.
    """
    c = (np.array(img.shape) - 1) / 2
    shifted = np.roll(img, (int(round(c[0] - y0)), int(round(c[1] - x0))), axis=(0, 1))
    return rotate(shifted, angle_deg, reshape=False, order=1), c[1], c[0]


def show_image(img, jpg=None, figsize=(9, 4.5)):
    """The FITS in band r (what is measured) and, if given, the colour JPG (only to look at)."""
    fig, ax = plt.subplots(1, 2 if jpg is not None else 1, figsize=figsize, squeeze=False)
    c = (np.array(img.shape) - 1) / 2
    _show(ax[0, 0], img, c[1], c[0], c[0])
    if jpg is not None:
        ax[0, 1].imshow(jpg), ax[0, 1].set_xticks([]), ax[0, 1].set_yticks([])
    fig.tight_layout()


def show_mask(img, mask, galaxy, figsize=(5, 5)):
    """C0: the galaxy; C1: masked pixels."""
    fig, ax = plt.subplots(figsize=figsize)
    c = (np.array(img.shape) - 1) / 2
    _show(ax, img, c[1], c[0], c[0])
    over = np.zeros(img.shape + (4,))
    over[galaxy] = to_rgba("C0", 0.35)
    over[mask] = to_rgba("C1", 0.6)
    ax.imshow(over, origin="lower")


def show_isophotes(img, t, x0, y0, half, every=4, figsize=(5, 5)):
    """One in every `every` fitted isophotes on the image."""
    fig, ax = plt.subplots(figsize=figsize)
    _show(ax, img, x0, y0, half)
    sma, eps, pa = (np.array(t[c])[::every] for c in ("sma", "ellipticity", "pa"))  # pa [deg]
    for s, e, p in zip(sma, eps, pa):
        ax.add_patch(Ellipse((x0, y0), 2 * s, 2 * s * (1 - e), angle=p, fill=False, lw=1, color="C1"))


def show_profiles(a, eps, pa, b, a_min, a_ref=None, figsize=(7, 5)):
    """ε(a) and PA(a); dotted: the ε peak a_eps_peak; grey band: a < a_min."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    ax1.plot(a, eps, "o", ms=3, color="C0")
    ax2.plot(a, pa, "o", ms=3, color="C0")
    for ax in (ax1, ax2):
        ax.axvspan(0, a_min, color="0.9")
        ax.axvline(b["a_eps_peak"], color="k", ls=":", lw=1)
        if a_ref:
            ax.axvline(a_ref, **REF)
    ax1.axhline(0.25, color="0.5", ls=":", lw=1)
    ax1.set_ylabel(r"$\varepsilon$"), ax2.set_ylabel("PA [deg]"), ax2.set_xlabel("a [arcsec]")
    ax1.set_xlim(0, 3 * b["a_eps_peak"])
    fig.tight_layout()


def show_phase(img, x0, y0, pa_bar, pixscale, r, a0, am, bm, a_eps_peak, r_phi, a_min, a_ref=None, figsize=(12, 5)):
    """The image with the bar on x and, against r [arcsec], A2/A0 and the m = 2 phase φ2.
    Dotted: ε peak a_eps_peak; dash-dot (C2): phase end r_phi; solid: the bar a = min(a_eps_peak, r_phi)."""
    a2, phi2 = np.hypot(am[:, 1], bm[:, 1]) / a0, np.degrees(np.unwrap(np.arctan2(bm[:, 1], am[:, 1])) / 2)
    radii = [(a_eps_peak, dict(color="k", ls=":", lw=1)), (r_phi, dict(color="C2", ls="-.", lw=1)),
             (np.fmin(a_eps_peak, r_phi), dict(color="k", ls="-", lw=1))]
    radii += [(a_ref, REF)] if a_ref else []
    xmax = 2.5 * max(a_eps_peak, np.nan_to_num(r_phi))
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.4])
    im, ax1, ax2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    rot, cx, cy = bar_on_x(img, x0, y0, pa_bar)
    _show(im, rot, cx, cy, 0.6 * xmax / pixscale)
    ax1.plot(r, a2, "o", ms=2, color="C0")
    ax2.plot(r, phi2, "o", ms=2, color="C0")
    for rad, kw in radii:
        if np.isfinite(rad):
            im.add_patch(plt.Circle((cx, cy), rad / pixscale, fill=False, **kw))
            for ax in (ax1, ax2):
                ax.axvline(rad, **kw)
    for ax in (ax1, ax2):
        ax.axvspan(0, a_min, color="0.9")
    ax1.axhline(0.2, color="0.5", ls=":", lw=1)
    ax1.set(ylabel="$A_2/A_0$", xlim=(0, xmax)), ax2.set(ylabel=r"$\varphi_2$ [deg]", xlabel="r [arcsec]", xlim=(0, xmax))
    fig.tight_layout()


def show_modes(img, r, a0, am, bm, x0, y0, radii_px, figsize=None):
    """Brightness along circles and its Fourier reconstruction with m = 0 and m = 0…2."""
    phi = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    fig, axes = plt.subplots(1, len(radii_px), figsize=figsize or (5 * len(radii_px), 3.5), squeeze=False)
    for ax, rp in zip(axes[0], radii_px):
        i = int(np.argmin(np.abs(r - rp)))
        vals = map_coordinates(img, [y0 + r[i] * np.sin(phi), x0 + r[i] * np.cos(phi)], order=1)
        m2 = a0[i] + am[i, 1] * np.cos(2 * phi) + bm[i, 1] * np.sin(2 * phi)
        ax.plot(np.degrees(phi), vals, ".", ms=2, color="0.5", label="pixels")
        ax.axhline(a0[i], color="k", lw=1, label="m = 0 (bulge + disc)")
        ax.plot(np.degrees(phi), m2, color="C1", lw=1, label="m = 0 + m = 2 (bar)")
        ax.set_xlabel(r"$\phi$ [deg]")
        ax.text(0.03, 0.95, f"r = {rp:.0f} px", transform=ax.transAxes, va="top")
        ax.legend(fontsize="small")
    fig.tight_layout()


def show_bar_only(bo, x0, y0, half, angle_deg, a_eps_px, w_px, figsize=(5, 5)):
    """Bar-only image (m = 2, 4, 6) with the bar on x; dotted: where the width is measured."""
    rot, cx, cy = bar_on_x(bo, x0, y0, angle_deg)
    fig, ax = plt.subplots(figsize=figsize)
    lim = np.nanpercentile(np.abs(rot), 99.5)
    ax.imshow(rot, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.plot(*boxy(a_eps_px, w_px / 2, 0, cx, cy), color="k", lw=1)
    for f in (0.5, 0.75):
        for s in (-1, 1):
            ax.axvline(cx + s * f * a_eps_px, color="k", lw=1, ls=":")
    ax.set_xlim(cx - half, cx + half), ax.set_ylim(cy - half, cy + half)
    ax.set_xticks([]), ax.set_yticks([])


def show_bar(img, res, pixscale, half, a_ref=None, figsize=(10, 5)):
    """The measured bar on the image, and on the image rotated with the bar on x
    (circles: the reference ends)."""
    x0, y0 = res["x0"], res["y0"]
    angle = res["pa_bar"] + 90  # back to the image frame, from +x
    a, w = res["a_eps"] / pixscale, 2 * res["b_bar"] / pixscale
    rot, cx, cy = bar_on_x(img, x0, y0, angle)
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    _show(ax[0], img, x0, y0, half)
    ax[0].plot(*boxy(a, w / 2, angle, x0, y0), color="C0", lw=1)
    _show(ax[1], rot, cx, cy, half)
    ax[1].plot(*boxy(a, w / 2, 0, cx, cy), color="C0", lw=1)
    if a_ref:
        for s in (-1, 1):
            ax[1].plot(cx + s * a_ref / pixscale, cy, "o", mfc="none", mec="k", ms=8)
    fig.tight_layout()


def show_bands(img, res, eps_prof, pixscale, a_ref, title=None, figsize=(10, 4)):
    """Superseded by show_method (this one shows only ε, not the phase cap).
    The bar measured in r (C0) and in z (C1) on the r image with the r bar on x, and on ε(a)."""
    angle = res["r"]["pa_bar"] + 90
    rot, cx, cy = bar_on_x(img, res["r"]["x0"], res["r"]["y0"], angle)
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1, 1.4]})
    _show(ax[0], rot, cx, cy, 1.6 * max(res["r"]["a_eps"], res["z"]["a_eps"], a_ref or 0) / pixscale)
    if a_ref:
        for s in (-1, 1):
            ax[0].plot(cx + s * a_ref / pixscale, cy, "o", mfc="none", mec="k", ms=8)
        ax[1].axvline(a_ref, **REF, label=f"reference: {a_ref:.1f}{ARCSEC}")
    for b, r in res.items():
        turn = r["pa_bar"] + 90 - angle
        ax[0].plot(*boxy(r["a_eps"] / pixscale, r["b_bar"] / pixscale, turn, cx, cy), color=BAND[b], lw=1)
        ax[1].plot(*eps_prof[b], ".", ms=3, color=BAND[b], label=f"{b}: a = {r['a_eps']:.1f}{ARCSEC}")
        ax[1].axvline(r["a_eps"], color=BAND[b], lw=1)
    ax[1].set(xlim=(0, 2.5 * max(r["a_eps"] for r in res.values())), xlabel="a [arcsec]", ylabel=r"$\varepsilon$")
    ax[1].legend(frameon=False)
    fig.tight_layout()


def _phase_profile(path, res, pixscale):
    """r [arcsec], A2/A0 and σφ of one band, recomputed from its FITS with the centre of res."""
    img = fits.getdata(path).astype(float)
    _, _, mask, galaxy = isophotes.sky_and_mask(img)
    x0, y0 = res["x0"], res["y0"]
    yy, xx = np.nonzero(galaxy)
    modes = fourier.polar_modes(img - res["sky"], mask, x0, y0, rmax=np.hypot(xx - x0, yy - y0).max())
    r, a2, sigma = fourier.phase_scatter(*modes, res["a_min"] / pixscale)
    return r * pixscale, a2, sigma


def _digits(v, e):
    """v with its error on the last digit: 8.1(5) = 8.1 ± 0.5; plain v without an error."""
    if not np.isfinite(e) or e <= 0:
        return f"{v:.1f}"
    d = max(0, -int(np.floor(np.log10(e))))
    return f"{v:.{d}f}({round(e * 10 ** d)})"


def _sizes(band, r):
    """Text over the image of one band: a and b with errors, in arcsec and (with z) kpc, and the PSF."""
    k = bar.kpc_per_arcsec(r["Z"]) if np.isfinite(r.get("Z", np.nan)) else np.nan
    lines = [f"band {band}"]
    for name, v, e in (("a", r["a_eps"], r["a_eps_err"]), ("b", r["b_bar"], r["b_bar_err"])):
        kpc = f" = {_digits(k * v, k * e)} kpc" if np.isfinite(k) else ""
        lines.append(f"${name}$ = {_digits(v, e)}{ARCSEC}{kpc}")
    return "\n".join(lines + [f"PSF {r['psf']:.1f}{ARCSEC}"])


def show_method(res, name, cut_dir, pixscale, a_ref=None, a_wz=None, survey="desi", horizontal=False, figsize=None):
    """The criteria of the bar length against the distance along the bar, in r (C0) and z (C1):
    the r image with the bar on x, ε with its peak a_eps_peak (▼), A2/A0 and the phase scatter σφ
    with the phase end r_phi (●, σφ = 0.1 rad). Solid: the bar a = min(a_eps_peak, r_phi);
    shaded, on the two phase rows: from the A2/A0 peak to the phase end.
    Dotted horizontals: the threshold of each criterion. Optional verticals,
    drawn only if given: the visual reference a_ref (black dashed) and Wang & Zhou 2025 a_wz
    (black dash-dot). Last row: the image of each band as observed, with its bar (dotted) and the
    visual reference (circle); above it, a and b with their error on the last digit,
    8.1(5) = 8.1 ± 0.5, in kpc when the galaxy has z, and the PSF.
    horizontal: the same panels side by side (for a notebook) instead of one column.
    res is {band: measure_galaxy result}; the profiles are read from cut_dir."""
    cut_dir = Path(cut_dir)
    prof = {b: (*_phase_profile(cut_dir / f"{name}_{survey}_{b}.fits", r, pixscale),
                *bar.profiles(Table.read(cut_dir / f"{name}_{survey}_{b}_iso.ecsv"), pixscale)[:2])
            for b, r in res.items()}
    xmax = 2 * np.nanmax([v for r in res.values() for v in (r["a_eps_peak"], r["r_phi"])] + [a_ref or 0, a_wz or 0])
    wz = dict(color="k", ls="-.", lw=1)
    wz_label = r"Wang \& Zhou" if plt.rcParams["text.usetex"] else "Wang & Zhou"

    if horizontal:  # one row: rotated image, ε, A2/A0, σφ, then the observed image of each band
        fig = plt.figure(figsize=figsize or (21, 3.8))
        gs = list(fig.add_gridspec(1, 4 + len(res), wspace=0.3, top=0.72, bottom=0.14))
    else:  # one column; below, the observed images side by side, as wide as the panels above
        fig = plt.figure(figsize=figsize or (5.5, 12.5))
        top, bottom = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.33], hspace=0.3, top=0.94, bottom=0.02)
        gs = list(top.subgridspec(4, 1, hspace=0.06)) + list(bottom.subgridspec(1, len(res), wspace=0.05))
    ax = [fig.add_subplot(gs[0])]
    ax += [fig.add_subplot(gs[k], sharex=ax[0]) for k in (1, 2, 3)]
    skies = [fig.add_subplot(g) for g in gs[4:]]
    r0 = res["r"]
    img = fits.getdata(cut_dir / f"{name}_{survey}_r.fits").astype(float) - r0["sky"]
    rot, cx, cy = bar_on_x(img, r0["x0"], r0["y0"], r0["pa_bar"] + 90)
    norm = ImageNormalize(rot, interval=PercentileInterval(99.8), stretch=AsinhStretch(0.03))
    ax[0].imshow(rot, origin="lower", cmap=CMAP, norm=norm, aspect="auto",
                 extent=(-cx * pixscale, (rot.shape[1] - cx) * pixscale, -cy * pixscale, (rot.shape[0] - cy) * pixscale))
    h = xmax if horizontal else 0.45 * xmax  # the panel is square in a row, wide in a column: no distortion
    ax[0].set_ylim(-h, h), ax[0].set_yticks([])

    ax_eps, ax_a2, ax_sig = ax[1:]  # the ε criterion first, then the two of the phase
    for b, (r, a2, sigma, a, eps) in prof.items():
        c, rb = BAND[b], res[b]
        e_pk = np.interp(rb["a_eps_peak"], a, eps)
        r_a2 = r[np.isfinite(sigma)][0] if np.isfinite(sigma).any() else np.nan  # σφ starts at the A2 peak
        for s in (-1, 1):
            if np.isfinite(r_a2) and np.isfinite(rb["r_phi"]):
                for axi in (ax_a2, ax_sig):
                    axi.axvspan(s * r_a2, s * rb["r_phi"], color=c, alpha=0.12, lw=0, zorder=0)
            ax_eps.plot(s * a, eps, color=c, lw=1)
            ax_a2.plot(s * r, a2, color=c, lw=1)
            ax_sig.plot(s * r, sigma, color=c, lw=1)
            ax_eps.plot(s * rb["a_eps_peak"], e_pk + 0.04, "v", color=c, ms=6)
            if np.isfinite(rb["r_phi"]):
                ax_sig.plot(s * rb["r_phi"], 0.1, "o", color=c, ms=5)
            for axi in ax:
                axi.axvline(s * rb["a_eps"], color=c, lw=1)
                if a_ref:
                    axi.axvline(s * a_ref, **REF)
                if a_wz:
                    axi.axvline(s * a_wz, **wz)
    xlabel = f"along the bar [{ARCSEC}]" if horizontal else "distance from the centre along the bar [arcsec]"
    for axi in ax if horizontal else ax[:3]:
        if horizontal:
            axi.set_xlabel(xlabel)
        else:
            axi.tick_params(labelbottom=False)
    for axi, y, text in ((ax_eps, 0.25, "0.25"), (ax_a2, 0.2, "0.2"), (ax_sig, 0.1, "0.1 rad")):
        axi.axhline(y, color="0.5", ls=":", lw=1)
        axi.text(0.01, y, text, transform=axi.get_yaxis_transform(), va="bottom", fontsize="x-small", color="0.4")
    seen = np.concatenate([p[1][p[0] < xmax] for p in prof.values()])
    ax_a2.set_ylim(0, 1.1 * np.nanmax(seen))  # only the A2/A0 inside the window
    ax_eps.set_ylim(top=max(np.nanmax(p[4][p[3] < xmax]) for p in prof.values()) + 0.1)  # room for ▼
    ax_eps.set_ylabel(r"$\varepsilon$"), ax_a2.set_ylabel("$A_2/A_0$")
    ax_sig.set(ylabel=r"$\sigma_{\varphi_2}$ [rad]", ylim=(0, 0.4), xlim=(-xmax, xmax), xlabel=xlabel)

    for sky, (b, rb) in zip(skies, res.items()):  # each band on its own image: what is drawn is what is seen
        img_b = fits.getdata(cut_dir / f"{name}_{survey}_{b}.fits").astype(float) - rb["sky"]
        _show(sky, img_b, rb["x0"], rb["y0"], 0.75 * xmax / pixscale)
        sky.plot(*boxy(rb["a_eps"] / pixscale, rb["b_bar"] / pixscale, rb["pa_bar"] + 90, rb["x0"], rb["y0"], c=4),
                 color=BAND[b], lw=1, ls=":")  # dotted: the image shows where the bar ends
        if a_ref:  # the visual reference as a circle of radius a_ref
            t = np.linspace(0, 2 * np.pi, 200)
            sky.plot(rb["x0"] + a_ref / pixscale * np.cos(t), rb["y0"] + a_ref / pixscale * np.sin(t), **REF)
        sky.set_aspect("equal", adjustable="datalim")
        sky.set_title(_sizes(b, rb), loc="left", fontsize="small", color=BAND[b])

    handles = [Line2D([], [], color=BAND[b], lw=1, label=f"bar {b}") for b in res]
    handles += [Line2D([], [], color="k", ls="", marker="v", label=r"$\varepsilon$ peak"),
                Line2D([], [], color="k", ls="", marker="o", label="phase end")]
    handles += [Patch(color="0.5", alpha=0.3, lw=0, label=r"$A_2$ peak $\to$ phase end")]
    handles += [Line2D([], [], **REF, label=f"visual reference: {a_ref:.1f}{ARCSEC}")] if a_ref else []
    handles += [Line2D([], [], **wz, label=f"{wz_label}: {a_wz:.1f}{ARCSEC}")] if a_wz else []
    if horizontal:
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize="small")
    else:
        ax[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                     fontsize="small")
    return fig
