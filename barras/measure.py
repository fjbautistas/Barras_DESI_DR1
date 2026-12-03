"""
Bar length and width of one galaxy.

    measure_fits("galaxy_r.fits", z=0.04)      # a FITS image of one band
    measure_image(img, pixscale=0.262, z=0.04)  # the same, from an array
    measure_galaxy(row, "outputs/cutouts")      # downloads the Legacy cutout first

Steps: sky and masks → isophotes (ellipse fit) → a_eps_peak, the first peak of ε
beyond max(A_MIN, R_MIN_KPC), with the bar PA (barras/bar.py) → r_phi, the end of
the constant m = 2 phase (barras/fourier.py) → bar length a_eps = min(a_eps_peak, r_phi)
→ a_even, half maximum of the even Fourier excess along the bar axis (fourier.even_half_max)
→ bar width on the image minus its axisymmetric light → disc from the outer
isophotes and deprojection → Petrosian size of the galaxy (barras/size.py).

Output, observed: projected on the sky (as in Alonso et al. 2024) and with the PSF in.
    a_eps, b_bar  bar semi-length and semi-width [arcsec]. a_eps_err, a_even_err: calibrated error per
                  galaxy (barras/errors.py: repeatability r − z ⊕ injected bars, 3–8 %); b_bar_err is the
                  PSF σ, FWHM / 2.355, the scale over which the seeing blurs an edge
    pa_bar  bar PA [deg, north through east]   eps_bar  ellipticity of the bar isophote
    a_eps_peak, r_phi  the two radii behind a_eps [arcsec] (r_phi NaN: the phase never turns, no cap)
    a_even  the other bar semi-length [arcsec]: half maximum of the even (m = 2, 4, 6) excess along the bar
            axis (shorter of φ2 and PA; a_even_phi2, a_even_pa); bit even_far when > max(r_phi, 2 a_eps)
    R50, R90      Petrosian radii of the galaxy on circles [arcsec]; R50_ell, R90_ell
                  on ellipses with the disc ε and PA (semi-major axes, for a_eps_dep / R)
    b_iso   semi-minor axis of the bar isophote [arcsec]; it includes bulge light,
            like contour widths such as the reference method's
    psf     PSF FWHM [arcsec] (given; NaN if unknown: then no errors)
    bits    quality bits, 0 = clean (BITS)
and the sizes on the disc plane (*_dep), with the disc ε and PA and the angle dphi
between bar and disc. The disc window (μ in nanomaggies) serves r and z alike.
The galaxy must be at the centre of the image, which must be sky-dominated
at its edges.
"""
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from barras import bar, cutout, errors, fourier, isophotes, size

A_MIN = 2.0  # arcsec: the bar is searched beyond ~1.5 PSF FWHM (DR10 r); provisional
R_MIN_KPC = 1.0  # kpc: and beyond nuclear rings/bars, resolved in nearby galaxies (S4G test)
I_MAX = 70.0  # deg: above this disc inclination the deprojection is not reliable
BITS = {  # quality bits of a measurement; 0 = clean
    "phase_capped": 1,        # the phase end cut the ε peak (a_eps = r_phi < a_eps_peak)
    "multi": 2,       # more than one candidate ε peak inside the phase end: look at the galaxy
    "inclined": 4,    # disc inclination above I_MAX
    "rz": 8,          # |a_r / a_z − 1| > 0.15 (set when both bands are measured)
    "no_peak": 16,    # no ε peak met the criteria: a_eps is the fallback, likely not a bar
    "off_centre": 32,  # the centre found is > 1 PSF FWHM from the cutout centre (the DESI position): in about
                       # half of them the fibre is off the nucleus and the bar is measured about the wrong point
    "even_far": 64,   # a_even > max(r_phi, 2 a_eps): a_even likely reached a ring, arm or source beyond the bar
    "unresolved": 128,  # x̂ = 1.233 a_eps / PSF < 2 (barras/errors.py): too small for the seeing, no error is given
}


def to_astro_pa(pa_img):
    """photutils angle (from +x, CCW) to PA from north through east (north +y, east -x)."""
    return (pa_img - 90) % 180


def disc(t, pixscale, a_eps, mu=(23.5, 25.0)):
    """Disc ε and PA (image frame): isophotes beyond 1.5 a_eps with mu[0] < μ_r < mu[1]
    (else the last 3); median ε, PA averaged on the doubled angle."""
    t = t[np.isin(t["stop_code"], isophotes.GOOD_STOP)]
    sma, intens, eps, pa = (np.asarray(t[c]) for c in ("sma", "intens", "ellipticity", "pa"))
    m_mu = 22.5 - 2.5 * np.log10(np.clip(intens, 1e-9, None) / pixscale ** 2)
    out = np.flatnonzero(sma * pixscale > 1.5 * a_eps)
    sel = out[(m_mu[out] > mu[0]) & (m_mu[out] < mu[1])]
    sel = sel if sel.size >= 3 else out[-3:]
    if not sel.size:
        return np.nan, np.nan
    t2 = np.radians(2 * pa[sel])
    return np.median(eps[sel]), np.degrees(np.arctan2(np.sin(t2).mean(), np.cos(t2).mean())) / 2 % 180


def deproject(length, dphi, eps_disc):
    """Length at dphi [deg] from the disc major axis, on the disc plane (thin disc, cos i = 1 - ε)."""
    return length * np.hypot(np.cos(np.radians(dphi)), np.sin(np.radians(dphi)) / (1 - eps_disc))


def even_length(img, mask, x0, y0, r, a0, am, bm, pixscale, a_min, a_eps_peak, r_phi, pa_img):
    """a_even [arcsec]: half-maximum radius of the even excess (fourier.even_half_max) along two fixed
    bar axes, the m = 2 phase φ2 at the first A2/A0 peak and the isophote PA (image frame, deg); the
    shorter of the two. Out to 4 × max(a_eps_peak, r_phi). Returns (a_even, along φ2, along PA)."""
    rmax = min(4 * np.fmax(a_eps_peak, r_phi) / pixscale, img.shape[0] / 2 - 3)
    if not np.isfinite(rmax):
        return np.nan, np.nan, np.nan
    if int(rmax) > len(r):  # beyond the galaxy radius: the modes out to rmax
        r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=rmax)
    n = int(rmax)
    r, a0, am, bm = r[:n], a0[:n], am[:n], bm[:n]
    r_min = a_min / pixscale
    along = [fourier.even_half_max(r, a0, am, bm, t, r_min) * pixscale
             for t in (fourier.bar_phase(r, a0, am, bm, r_min), np.radians(pa_img))]
    return np.fmin(*along), *along


def measure_image(img, pixscale, z=None, a_min=A_MIN, iso_path=None, reuse_iso=False, psf=np.nan):
    """Bar of the galaxy at the centre of img (2D array, one band, linear flux); psf is the
    PSF FWHM [arcsec] of the image, which gives the errors.
    The isophotes are written to iso_path; with reuse_iso they are read from there if the file
    exists (the fit is 99 % of the time: re-measuring after a change downstream takes seconds)."""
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
    a_min = np.fmax(a_min, R_MIN_KPC / bar.kpc_per_arcsec(z)) if z is not None else a_min
    b = bar.bar_from_profile(a, eps, pa, a_min)

    r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=r_gal)
    r_phi = fourier.phase_end(r, a0, am, bm, a_min / pixscale) * pixscale
    a_eps = np.fmin(b["a_eps_peak"], r_phi)  # fmin ignores NaN: no phase end, no cap
    no_peak = b["a_cand"].size == 0
    pa_b, eps_b = b["pa_bar"], b["eps_bar"]
    if a_eps < b["a_eps_peak"]:  # capped by the phase: PA and ε of the isophote where the bar ends, not of the dropped peak
        i = np.argmin(np.abs(a - a_eps))
        pa_b, eps_b = pa[i], eps[i]
    if no_peak:  # the fallback (most elongated isophote) is usually the outer disc, not a bar: no values
        a_eps = pa_b = eps_b = np.nan
    b_bar = fourier.bar_width(np.where(mask, np.nan, img), x0, y0, r, a0, a_eps / pixscale, pa_b) * pixscale / 2
    a_even, a_even_phi2, a_even_pa = even_length(img, mask, x0, y0, r, a0, am, bm, pixscale, a_min,
                                                 b["a_eps_peak"], r_phi, pa_b)
    if no_peak:  # not a bar (bit no_peak): no a_even either
        a_even = a_even_phi2 = a_even_pa = np.nan

    eps_d, pa_d = disc(t, pixscale, b["a_eps_peak"])
    r50, r90 = np.multiply(size.petrosian(img, mask, x0, y0), pixscale)
    r50e, r90e = np.multiply(size.petrosian(img, mask, x0, y0, eps_d, pa_d), pixscale)
    dphi = bar.axis_diff(pa_b, pa_d)
    inside = b["a_cand"][~(b["a_cand"] > r_phi)]  # candidates not beyond the phase end
    bits = (BITS["phase_capped"] * (a_eps < b["a_eps_peak"]) + BITS["multi"] * (inside.size > 1)
            + BITS["inclined"] * (np.degrees(np.arccos(1 - eps_d)) > I_MAX)
            + BITS["no_peak"] * no_peak + BITS["off_centre"] * (d_centre > psf)  # psf NaN: not flagged
            + BITS["even_far"] * (a_even > np.fmax(r_phi, 2 * a_eps))  # fmax skips one NaN; both NaN: not flagged
            + BITS["unresolved"] * (errors.x_hat(a_eps, psf) < errors.X_MIN))  # NaN a_eps or psf: not flagged
    return {
        "a_eps": a_eps, "a_eps_err": float(a_eps * np.log(10) * errors.log_error("a_eps", a_eps, psf)),
        "a_even": a_even, "a_even_err": float(a_even * np.log(10) * errors.log_error("a_even", a_eps, psf)),
        "a_even_phi2": a_even_phi2, "a_even_pa": a_even_pa,
        "b_bar": b_bar, "b_bar_err": psf / 2.355,
        "pa_bar": to_astro_pa(pa_b), "eps_bar": eps_b, "a_eps_peak": b["a_eps_peak"], "r_phi": r_phi,
        "b_iso": a_eps * (1 - eps_b), "R50": r50, "R90": r90, "R50_ell": r50e, "R90_ell": r90e,
        "a_eps_dep": deproject(a_eps, dphi, eps_d), "b_bar_dep": deproject(b_bar, 90 - dphi, eps_d),
        "eps_disc": eps_d, "pa_disc": to_astro_pa(pa_d), "dphi": dphi, "a_min": a_min, "psf": psf,
        "bits": int(bits),
        "x0": x0, "y0": y0, "d_centre": d_centre, "sky": sky, "sky_std": sky_std, "a_max_iso": a.max(),
    }


def measure_fits(path, z=None, pixscale=None, hdu=0, **kw):
    """Bar from a FITS image; the pixel scale is read from the WCS if not given."""
    img, header = fits.getdata(path, hdu, header=True)
    if pixscale is None:
        pixscale = float(np.sqrt(abs(np.linalg.det(WCS(header).pixel_scale_matrix))) * 3600)
    return measure_image(img, pixscale, z, **kw)


def measure_galaxy(row, cut_dir, survey="desi", a_min=A_MIN, band="r", reuse_iso=False):
    """Bar of one row of a sample (TARGETID, RA, DEC, Z, SHAPE_R; Z may be NaN): Legacy cutout, then measure."""
    name, z = str(row.TARGETID), (row.Z if np.isfinite(row.Z) else None)
    cut_px = int(cutout.cutout_size(row.SHAPE_R, survey))
    paths = cutout.download(row.RA, row.DEC, cut_px, cut_dir, name, survey, band)
    psf = json.loads(paths["psf"].read_text())[band] if "psf" in paths else np.nan
    out = measure_image(fits.getdata(paths["fits"]), cutout.pixscale(survey), z, a_min,
                        iso_path=Path(cut_dir) / f"{name}_{survey}_{band}_iso.ecsv", reuse_iso=reuse_iso, psf=psf)
    return {"TARGETID": row.TARGETID, "RA": row.RA, "DEC": row.DEC, "Z": row.Z, "survey": survey, "band": band, **out}
