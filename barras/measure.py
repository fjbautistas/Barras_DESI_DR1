"""
Bar of one galaxy, from an image centred on it and sky-dominated at its edges:

    measure_fits("galaxy_r.fits", z=0.04)       # one band of a FITS image
    measure_image(img, pixscale=0.262, z=0.04)   # the same, from an array
    measure_galaxy(row, "outputs/cutouts")       # downloads the Legacy cutout first

Sky and masks → isophotes → a_eps_peak, first ε peak beyond max(A_MIN, R_MIN_KPC) (bar.py), or, if
there is none, beyond max(A_MIN_RETRY, R_MIN_KPC) (bit 256) →
r_phi, end of the constant m = 2 phase (fourier.py) → a_eps = min(a_eps_peak, r_phi) → a_even,
half maximum of the even excess along the bar → width on the image minus A0 → disc and
deprojection → Petrosian radii (size.py).

Sizes [arcsec] are observed: projected on the sky (as Alonso et al. 2024) and with the PSF in.
    a_eps, a_even        bar semi-lengths; *_err from errors.py (needs psf, the PSF FWHM)
    a_even_phi2, a_even_pa   a_even along φ2 and along the isophote PA (a_even is the shorter)
    b_bar, b_bar_err     semi-width, and the PSF σ = FWHM / 2.355 (NaN without b_bar or with bit 128)
    pa_bar               bar PA [deg, north through east]; eps_bar, ellipticity of its isophote
    a_eps_peak, r_phi    the two radii behind a_eps (r_phi NaN: the phase never turns)
    b_iso                semi-minor axis of the bar isophote (includes bulge light)
    R50, R90             Petrosian radii on circles; R50_ell, R90_ell on disc ellipses (semi-major)
    *_dep, eps_disc, pa_disc, dphi   sizes on the disc plane, disc ε and PA, bar–disc angle
    bits                 quality bits (BITS), 0 = clean
The disc window (μ from nanomaggies) is used for r and z alike.
"""
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from barras import bar, cutout, errors, fourier, isophotes, size

A_MIN = 2.0  # arcsec: ~1.5 PSF FWHM in DR10 r; provisional
A_MIN_RETRY = 1.0  # arcsec: second search when nothing is found beyond A_MIN (bars of a few PSF)
R_MIN_KPC = 1.0  # kpc: beyond nuclear rings and bars of nearby galaxies (S4G test)
I_MAX = 70.0  # deg: disc inclination above which the deprojection is not reliable
BITS = {
    "phase_capped": 1,  # the phase end cut the ε peak (a_eps = r_phi < a_eps_peak)
    "multi": 2,         # more than one candidate ε peak inside the phase end: look at the galaxy
    "inclined": 4,      # disc inclination above I_MAX
    "rz": 8,            # |a_r / a_z − 1| > 0.15 (set when both bands are measured)
    "no_peak": 16,      # no ε peak met the criteria: likely not a bar; a_eps, a_even, b_bar, pa_bar are NaN
    "off_centre": 32,   # centre > 1 PSF FWHM from the cutout centre (DESI position): often the fibre is off the nucleus
    "even_far": 64,     # a_even > max(r_phi, 2 a_eps): likely a ring, arm or source beyond the bar
    "unresolved": 128,  # x̂ = 1.233 a_eps / PSF < 2 (errors.py): too small for the seeing, no error
    "retry": 256,       # no ε peak beyond a_min; found in the second search, beyond A_MIN_RETRY
}


def to_astro_pa(pa_img):
    """photutils angle (from +x, CCW) to PA from north through east (north +y, east −x)."""
    return (pa_img - 90) % 180


def disc(t, pixscale, a, mu=(23.5, 25.0)):
    """Disc ε (median) and PA [deg, image frame] of the isophotes beyond 1.5 a [arcsec] with
    mu[0] < μ < mu[1] mag arcsec⁻², or of the last 3 beyond 1.5 a."""
    t = t[np.isin(t["stop_code"], isophotes.GOOD_STOP)]
    sma, intens, eps, pa = (np.asarray(t[c]) for c in ("sma", "intens", "ellipticity", "pa"))
    m_mu = 22.5 - 2.5 * np.log10(np.clip(intens, 1e-9, None) / pixscale ** 2)
    out = np.flatnonzero(sma * pixscale > 1.5 * a)
    sel = out[(m_mu[out] > mu[0]) & (m_mu[out] < mu[1])]
    sel = sel if sel.size >= 3 else out[-3:]
    return (np.median(eps[sel]), bar.axis_mean(pa[sel])) if sel.size else (np.nan, np.nan)


def deproject(length, dphi, eps_disc):
    """Length at dphi [deg] from the disc major axis, on the plane of a thin disc (cos i = 1 − ε)."""
    return length * np.hypot(np.cos(np.radians(dphi)), np.sin(np.radians(dphi)) / (1 - eps_disc))


def even_length(img, mask, x0, y0, r, a0, am, bm, pixscale, a_min, a_eps_peak, r_phi, pa_img):
    """(a_even, along φ2, along PA) [arcsec]: fourier.even_half_max along the m = 2 phase at the first
    A2/A0 peak and along the isophote PA [deg, image frame], out to 4 max(a_eps_peak, r_phi)."""
    rmax = min(4 * np.fmax(a_eps_peak, r_phi) / pixscale, img.shape[0] / 2 - 3)
    if not np.isfinite(rmax):
        return np.nan, np.nan, np.nan
    if int(rmax) > len(r):
        r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=rmax)
    n, r_min = int(rmax), a_min / pixscale
    r, a0, am, bm = r[:n], a0[:n], am[:n], bm[:n]
    along = [fourier.even_half_max(r, a0, am, bm, t, r_min) * pixscale
             for t in (fourier.bar_phase(r, a0, am, bm, r_min), np.radians(pa_img))]
    return np.fmin(*along), *along


def measure_image(img, pixscale, z=None, a_min=A_MIN, iso_path=None, reuse_iso=False, psf=np.nan):
    """Bar of the galaxy at the centre of img (one band, linear flux); psf is the PSF FWHM [arcsec].

    The isophotes are written to iso_path, or read from it with reuse_iso if it exists (the fit
    takes 99 % of the time).
    """
    img = np.asarray(img, dtype=float)
    sky, sky_std, mask, galaxy = isophotes.sky_and_mask(img)
    img = img - sky
    x0, y0 = isophotes.galaxy_centre(img, galaxy)
    yy, xx = np.nonzero(galaxy)
    r_gal = np.hypot(xx - x0, yy - y0).max()
    d_centre = np.hypot(x0 - (img.shape[1] - 1) / 2, y0 - (img.shape[0] - 1) / 2) * pixscale

    if reuse_iso and iso_path and Path(iso_path).exists():
        t = Table.read(iso_path)
    else:
        t = isophotes.fit_isophotes(img, mask, x0, y0, maxsma=r_gal)
        if iso_path:
            t.write(iso_path, overwrite=True)
    a, eps, pa = bar.profiles(t, pixscale)
    floor = R_MIN_KPC / bar.kpc_per_arcsec(z) if z is not None else 0.0
    a_min = np.fmax(a_min, floor)
    b = bar.bar_from_profile(a, eps, pa, a_min)
    retry = b["a_cand"].size == 0 and np.fmax(A_MIN_RETRY, floor) < a_min
    if retry:  # the bar of a small galaxy can peak inside a_min: search again from A_MIN_RETRY
        b2 = bar.bar_from_profile(a, eps, pa, np.fmax(A_MIN_RETRY, floor))
        retry = b2["a_cand"].size > 0
        if retry:
            a_min, b = np.fmax(A_MIN_RETRY, floor), b2

    r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=r_gal)
    r_phi = fourier.phase_end(r, a0, am, bm, a_min / pixscale) * pixscale
    a_eps = np.fmin(b["a_eps_peak"], r_phi)  # r_phi NaN: no cap
    pa_b, eps_b = b["pa_bar"], b["eps_bar"]
    if a_eps < b["a_eps_peak"]:  # capped: the isophote where the bar ends, not the dropped peak
        i = np.argmin(np.abs(a - a_eps))
        pa_b, eps_b = pa[i], eps[i]
    no_peak = b["a_cand"].size == 0
    if no_peak:  # the fallback is usually the outer disc: no bar
        a_eps = pa_b = eps_b = np.nan
    b_bar = fourier.bar_width(np.where(mask, np.nan, img), x0, y0, r, a0, a_eps / pixscale, pa_b) * pixscale / 2
    a_even, a_even_phi2, a_even_pa = ((np.nan,) * 3 if no_peak else even_length(
        img, mask, x0, y0, r, a0, am, bm, pixscale, a_min, b["a_eps_peak"], r_phi, pa_b))

    eps_d, pa_d = disc(t, pixscale, b["a_eps_peak"])
    r50, r90 = np.multiply(size.petrosian(img, mask, x0, y0), pixscale)
    r50e, r90e = np.multiply(size.petrosian(img, mask, x0, y0, eps_d, pa_d), pixscale)
    dphi = bar.axis_diff(pa_b, pa_d)
    inside = b["a_cand"][~(b["a_cand"] > r_phi)]
    # comparisons with NaN are False: a missing a_eps, r_phi or psf sets no bit
    bits = (BITS["phase_capped"] * (a_eps < b["a_eps_peak"]) + BITS["multi"] * (inside.size > 1)
            + BITS["inclined"] * (np.degrees(np.arccos(1 - eps_d)) > I_MAX)
            + BITS["no_peak"] * no_peak + BITS["off_centre"] * (d_centre > psf)
            + BITS["even_far"] * (a_even > np.fmax(r_phi, 2 * a_eps))
            + BITS["unresolved"] * (errors.x_hat(a_eps, psf) < errors.X_MIN) + BITS["retry"] * retry)
    return {
        "a_eps": a_eps, "a_eps_err": float(a_eps * np.log(10) * errors.log_error("a_eps", a_eps, psf)),
        "a_even": a_even, "a_even_err": float(a_even * np.log(10) * errors.log_error("a_even", a_eps, psf)),
        "a_even_phi2": a_even_phi2, "a_even_pa": a_even_pa,
        "b_bar": b_bar, "b_bar_err": psf / 2.355 if np.isfinite(b_bar) and not bits & BITS["unresolved"] else np.nan,
        "pa_bar": to_astro_pa(pa_b), "eps_bar": eps_b, "a_eps_peak": b["a_eps_peak"], "r_phi": r_phi,
        "b_iso": a_eps * (1 - eps_b), "R50": r50, "R90": r90, "R50_ell": r50e, "R90_ell": r90e,
        "a_eps_dep": deproject(a_eps, dphi, eps_d), "b_bar_dep": deproject(b_bar, 90 - dphi, eps_d),
        "eps_disc": eps_d, "pa_disc": to_astro_pa(pa_d), "dphi": dphi, "a_min": a_min, "psf": psf,
        "bits": int(bits),
        "x0": x0, "y0": y0, "d_centre": d_centre, "sky": sky, "sky_std": sky_std, "a_max_iso": a.max(),
    }


def measure_fits(path, z=None, pixscale=None, hdu=0, **kw):
    """measure_image on a FITS image; the pixel scale is read from the WCS if not given."""
    img, header = fits.getdata(path, hdu, header=True)
    if pixscale is None:
        pixscale = float(np.sqrt(abs(np.linalg.det(WCS(header).pixel_scale_matrix))) * 3600)
    return measure_image(img, pixscale, z, **kw)


def measure_galaxy(row, cut_dir, survey="desi", a_min=A_MIN, band="r", reuse_iso=False):
    """measure_image on the Legacy cutout of a sample row (TARGETID, RA, DEC, Z, SHAPE_R; Z may be NaN)."""
    name, z = str(row.TARGETID), (row.Z if np.isfinite(row.Z) else None)
    paths = cutout.download(row.RA, row.DEC, int(cutout.cutout_size(row.SHAPE_R, survey)), cut_dir, name, survey, band)
    psf = json.loads(paths["psf"].read_text())[band] if "psf" in paths else np.nan
    out = measure_image(fits.getdata(paths["fits"]), cutout.pixscale(survey), z, a_min,
                        iso_path=Path(cut_dir) / f"{name}_{survey}_{band}_iso.ecsv", reuse_iso=reuse_iso, psf=psf)
    return {"TARGETID": row.TARGETID, "RA": row.RA, "DEC": row.DEC, "Z": row.Z, "survey": survey, "band": band, **out}
