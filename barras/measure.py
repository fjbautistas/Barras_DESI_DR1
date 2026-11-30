"""
Bar length and width of one galaxy.

    measure_fits("galaxy_r.fits", z=0.04)      # a FITS image of one band
    measure_image(img, pixscale=0.262, z=0.04)  # the same, from an array
    measure_galaxy(row, "outputs/cutouts")      # downloads the Legacy cutout first

Steps: sky and masks → isophotes (ellipse fit) → a_eps, the first peak of ε
beyond max(A_MIN, R_MIN_KPC), with the bar PA (src/bar.py) → r_phi, the end of
the constant m = 2 phase (src/fourier.py) → bar length a_bar = min(a_eps, r_phi)
→ bar width from the bulge-free Fourier image → disc from the outer isophotes
and deprojection → physical size with z (NaN without z).

Output, projected on the sky (as in Alonso et al. 2024):
    a_bar   bar semi-length [arcsec]           L_kpc = 2 a_bar  [kpc]
    a_eps, r_phi  the two radii behind a_bar [arcsec] (r_phi NaN: the phase never turns, no cap)
    R50, R90      Petrosian radii of the galaxy on circles [arcsec] (src/size.py); R50_ell, R90_ell
                  on ellipses with the disc ε and PA (semi-major axes, for a_bar_dep / R)
    W_bar   bar full width  [arcsec]           W_kpc            [kpc]
    pa_bar  bar PA [deg, north through east]   eps_bar  ellipticity of the bar isophote
    b_iso   semi-minor axis of that isophote [arcsec]; it includes bulge light,
            like contour widths such as the reference method's
    flag_eps, flag_end, flag_pa   quality flags (src/bar.py)
and the same sizes on the disc plane (*_dep), with the disc ε and PA and the
angle dphi between bar and disc. The disc window (μ in nanomaggies) serves r and z
alike: with S4G orientations it gives the same deprojection in both bands.
The galaxy must be at the centre of the image, which must be sky-dominated
at its edges.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from src import bar, cutout, fourier, isophotes, size

A_MIN = 2.0  # arcsec: the bar is searched beyond ~1.5 PSF FWHM (DR10 r); provisional
R_MIN_KPC = 1.0  # kpc: and beyond nuclear rings/bars, resolved in nearby galaxies (S4G test)
S_REF = 0.039  # dex: scatter of log(a/reference) not explained by |r − z| (cross-validated on the 448)
I_MAX = 70.0  # deg: above this disc inclination the deprojection is not reliable


def to_astro_pa(pa_img):
    """photutils angle (from +x, CCW) to PA from north through east (north +y, east -x)."""
    return (pa_img - 90) % 180


def disc(t, pixscale, a_bar, mu=(23.5, 25.0)):
    """Disc ε and PA (image frame): isophotes beyond 1.5 a_bar with mu[0] < μ_r < mu[1]
    (else the last 3); median ε, PA averaged on the doubled angle."""
    t = t[np.isin(t["stop_code"], isophotes.GOOD_STOP)]
    sma, intens, eps, pa = (np.asarray(t[c]) for c in ("sma", "intens", "ellipticity", "pa"))
    m_mu = 22.5 - 2.5 * np.log10(np.clip(intens, 1e-9, None) / pixscale ** 2)
    out = np.flatnonzero(sma * pixscale > 1.5 * a_bar)
    sel = out[(m_mu[out] > mu[0]) & (m_mu[out] < mu[1])]
    sel = sel if sel.size >= 3 else out[-3:]
    if not sel.size:
        return np.nan, np.nan
    t2 = np.radians(2 * pa[sel])
    return np.median(eps[sel]), np.degrees(np.arctan2(np.sin(t2).mean(), np.cos(t2).mean())) / 2 % 180


def deproject(length, dphi, eps_disc):
    """Length at dphi [deg] from the disc major axis, on the disc plane (thin disc, cos i = 1 - ε)."""
    return length * np.hypot(np.cos(np.radians(dphi)), np.sin(np.radians(dphi)) / (1 - eps_disc))


def measure_image(img, pixscale, z=None, a_min=A_MIN, iso_path=None, reuse_iso=False):
    """Bar of the galaxy at the centre of img (2D array, one band, linear flux).
    The isophotes are written to iso_path; with reuse_iso they are read from there if the file
    exists (the fit is 99 % of the time: re-measuring after a change downstream takes seconds)."""
    img = np.asarray(img, dtype=float)
    sky, sky_std, mask, galaxy = isophotes.sky_and_mask(img)
    img = img - sky
    x0, y0 = isophotes.galaxy_centre(img, galaxy)
    yy, xx = np.nonzero(galaxy)
    r_gal = np.hypot(xx - x0, yy - y0).max()

    if reuse_iso and iso_path and Path(iso_path).exists():
        t = Table.read(iso_path)
    else:
        t = isophotes.fit_isophotes(img, mask, x0, y0, maxsma=r_gal)
        if iso_path:
            t.write(iso_path, overwrite=True)
    a, eps, pa = bar.profiles(t, pixscale)
    scale = bar.kpc_per_arcsec(z) if z is not None else np.nan
    a_min = np.fmax(a_min, R_MIN_KPC / scale)  # without z, scale is NaN and fmax keeps a_min
    b = bar.bar_from_profile(a, eps, pa, a_min)

    r, a0, am, bm = fourier.polar_modes(img, mask, x0, y0, rmax=r_gal)
    r_phi = fourier.phase_end(r, a0, am, bm, a_min / pixscale) * pixscale
    a_bar = np.fmin(b["a_eps"], r_phi)  # fmin ignores NaN: no phase end, no cap
    w = fourier.bar_width(x0, y0, r, am, bm, a_bar / pixscale, b["pa_bar"]) * pixscale

    eps_d, pa_d = disc(t, pixscale, b["a_eps"])
    r50, r90 = np.multiply(size.petrosian(img, mask, x0, y0), pixscale)
    r50e, r90e = np.multiply(size.petrosian(img, mask, x0, y0, eps_d, pa_d), pixscale)
    dphi = bar.axis_diff(b["pa_bar"], pa_d)
    a_dep, w_dep = deproject(a_bar, dphi, eps_d), deproject(w, 90 - dphi, eps_d)
    return {
        "a_bar": a_bar, "a_eps": b["a_eps"], "r_phi": r_phi, "W_bar": w,
        "pa_bar": to_astro_pa(b["pa_bar"]), "eps_bar": b["eps_bar"], "b_iso": a_bar * (1 - b["eps_bar"]),
        "L_kpc": 2 * a_bar * scale, "W_kpc": w * scale,
        "a_bar_dep": a_dep, "W_bar_dep": w_dep, "L_kpc_dep": 2 * a_dep * scale, "W_kpc_dep": w_dep * scale,
        "eps_disc": eps_d, "pa_disc": to_astro_pa(pa_d), "dphi": dphi, "a_min": a_min,
        "R50": r50, "R90": r90, "R50_ell": r50e, "R90_ell": r90e,
        "flag_eps": b["flag_eps"], "flag_end": b["flag_end"], "flag_pa": b["flag_pa"],
        "x0": x0, "y0": y0, "sky": sky, "sky_std": sky_std, "a_max_iso": a.max(),
    }


def measure_fits(path, z=None, pixscale=None, hdu=0, **kw):
    """Bar from a FITS image; the pixel scale is read from the WCS if not given."""
    img, header = fits.getdata(path, hdu, header=True)
    if pixscale is None:
        pixscale = float(np.sqrt(abs(np.linalg.det(WCS(header).pixel_scale_matrix))) * 3600)
    return measure_image(img, pixscale, z, **kw)


def combine_bands(r, z):
    """Final bar from the r and z measurements (dicts or table columns of measure_image):
    a_bar = (a_r + a_z) / 2, error² = (|a_r − a_z| / 2)² + (a_bar ln10 S_REF)², and flags
    flag_rz   |a_r / a_z − 1| > 0.15: look at the galaxy
    flag_cap  the phase cut the ε peak in some band
    flag_incl disc inclination (r band, cos i = 1 − ε) above I_MAX"""
    a = (r["a_bar"] + z["a_bar"]) / 2
    return {"a_bar": a, "a_bar_err": np.hypot((r["a_bar"] - z["a_bar"]) / 2, a * np.log(10) * S_REF),
            "a_bar_dep": (r["a_bar_dep"] + z["a_bar_dep"]) / 2,
            "flag_rz": abs(r["a_bar"] / z["a_bar"] - 1) > 0.15,
            "flag_cap": (r["a_bar"] < r["a_eps"]) | (z["a_bar"] < z["a_eps"]),
            "flag_incl": np.degrees(np.arccos(1 - r["eps_disc"])) > I_MAX}


def measure_galaxy(row, cut_dir, survey="desi", a_min=A_MIN, band="r", reuse_iso=False):
    """Bar of one row of a sample (TARGETID, RA, DEC, Z, SHAPE_R; Z may be NaN): Legacy cutout, then measure."""
    name, z = str(row.TARGETID), (row.Z if np.isfinite(row.Z) else None)
    cut_px = int(cutout.cutout_size(row.SHAPE_R, survey))
    paths = cutout.download(row.RA, row.DEC, cut_px, cut_dir, name, survey, band)
    out = measure_image(fits.getdata(paths["fits"]), cutout.pixscale(survey), z, a_min,
                        iso_path=Path(cut_dir) / f"{name}_{survey}_{band}_iso.ecsv", reuse_iso=reuse_iso)
    return {"TARGETID": row.TARGETID, "Z": row.Z, "survey": survey, "band": band, **out}
