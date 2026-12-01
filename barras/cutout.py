"""
Cutouts from the Legacy Survey viewer: FITS (flux, nanomaggies) to measure,
JPG to look at. The viewer also serves SDSS images, resampled at their
native scale, so both surveys go through the same code. The size of the
cutout comes from the Tractor SHAPE_R, queried in Astro Data Lab when the
sample does not have it. The PSF FWHM of a DESI cutout (not in its header)
is the psfsize of the Tractor source at the centre, asked to the viewer.
"""
import io
import json
import re
import time
from pathlib import Path
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

VIEWER = "https://www.legacysurvey.org/viewer"
SURVEYS = {  # layer, native pixel scale [arcsec/px]
    "desi": ("ls-dr10", 0.262),
    "sdss": ("sdss", 0.396),
}
ENDPOINT = {"fits": "fits-cutout", "jpg": "jpeg-cutout"}
MAGIC = {"fits": b"SIMPLE", "jpg": b"\xff\xd8"}  # the viewer answers errors with HTML
TAP = "https://datalab.noirlab.edu/tap/sync"  # accepts boxes joined by OR, not CIRCLE nor uploads


def pixscale(survey):
    return SURVEYS[survey][1]


def cutout_size(shape_r, survey="desi", n_re=4.0, min_px=128, max_px=1024):
    """Side in px: the field reaches n_re half-light radii from the centre."""
    side = 2 * n_re * np.asarray(shape_r) / pixscale(survey)
    return np.clip(np.round(side), min_px, max_px).astype(int)


def cutout_url(ra, dec, size, survey="desi", kind="fits", band="r"):
    layer, scale = SURVEYS[survey]
    url = (f"{VIEWER}/{ENDPOINT[kind]}?ra={ra:.6f}&dec={dec:.6f}"
           f"&layer={layer}&pixscale={scale}&size={size}")
    return url + (f"&bands={band}" if kind == "fits" else "")


def cutout_paths(out_dir, name, survey="desi", band="r"):
    out_dir = Path(out_dir)
    return {"fits": out_dir / f"{name}_{survey}_{band}.fits", "jpg": out_dir / f"{name}_{survey}.jpg"}


def _get(url, tries=6, wait=5.0):
    """Contents of url, with retries: the viewer answers 429 when queried too fast, and
    5xx, timeouts or cut connections now and then; other HTTP errors are raised at once."""
    for k in range(tries):
        try:
            return urlopen(url, timeout=120).read()
        except HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
        except (URLError, TimeoutError, IncompleteRead, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(wait * 2**k * (1 + 0.2 * np.random.rand()))  # jitter: parallel jobs do not retry in step


def psf_fwhm(ra, dec, half=1.0):
    """PSF FWHM [arcsec] in g, r, z at (ra, dec): psfsize of the Legacy DR10 Tractor source
    within ±half arcsec, from the viewer's catalogue page (the server of the cutouts; it
    answers an HTML table). NaN where there is no source or the value is not a PSF (0.5–4″)."""
    d = half / 3600
    dr = d / np.cos(np.radians(dec))
    url = f"{VIEWER}/ls-dr10/cat.json?ralo={ra - dr:.6f}&rahi={ra + dr:.6f}&declo={dec - d:.6f}&dechi={dec + d:.6f}"
    row = dict(re.findall(r"<th>(\w+)</th>\s*<td>([^<]*)</td>", _get(url).decode()))
    out = {}
    for b in "grz":
        v = float(row.get(f"psfsize_{b}", "nan"))
        out[b] = v if 0.5 <= v <= 4 else np.nan
    return out


def download(ra, dec, size, out_dir, name, survey="desi", band="r"):
    """FITS in one band and colour JPG of the same field, and for DESI the PSF FWHM in g, r, z
    (a .json next to them); skips existing files."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    paths = cutout_paths(out_dir, name, survey, band)
    for kind, path in paths.items():
        if not path.exists():
            path.write_bytes(_get(cutout_url(ra, dec, size, survey, kind, band)))
        if not path.read_bytes()[:6].startswith(MAGIC[kind]):
            path.unlink()
            raise RuntimeError(f"{name}: the viewer did not return a {kind}")
    if survey == "desi":
        paths["psf"] = Path(out_dir) / f"{name}_{survey}_psf.json"
        if not paths["psf"].exists():  # written whole, then renamed: r and z may run at once
            tmp = paths["psf"].with_suffix(f".{band}.tmp")
            tmp.write_text(json.dumps(psf_fwhm(ra, dec)))
            tmp.replace(paths["psf"])
    return paths


def tractor_shape(ra, dec, radius=1.0, batch=100):
    """SHAPE_R [arcsec] and TYPE of the nearest Legacy DR10 Tractor source within radius [arcsec]
    of each position; NaN and None where there is none. DUP rows (shapeless copies of an atlas
    galaxy) are skipped."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = pd.DataFrame({"SHAPE_R": np.nan, "TYPE": None}, index=range(len(ra)))
    d = radius / 3600
    for s in range(0, len(ra), batch):
        r, de = ra[s:s + batch], dec[s:s + batch]
        dr = d / np.cos(np.radians(de))
        boxes = " OR ".join(f"(ra BETWEEN {a - x:.7f} AND {a + x:.7f} AND dec BETWEEN {b - d:.7f} AND {b + d:.7f})"
                            for a, b, x in zip(r, de, dr))
        query = f"SELECT ra, dec, shape_r, type FROM ls_dr10.tractor WHERE type <> 'DUP' AND ({boxes})"
        body = urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
        cat = pd.read_csv(io.StringIO(urlopen(TAP, body, timeout=300).read().decode()))
        if cat.empty:
            continue
        i, sep, _ = SkyCoord(r * u.deg, de * u.deg).match_to_catalog_sky(SkyCoord(cat.ra.values * u.deg, cat.dec.values * u.deg))
        ok = sep.arcsec <= radius
        out.loc[s + np.flatnonzero(ok), ["SHAPE_R", "TYPE"]] = cat.iloc[i[ok]][["shape_r", "type"]].values
    return out
