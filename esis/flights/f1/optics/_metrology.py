"""Our own measurements of the optics which flew, from the esis-data-2019 repository."""

import pathlib
import numpy as np
import scipy.ndimage
from esis.flights.f1.data._fits._fits import _path_cache, _retrieve

__all__ = []

_url = (
    "https://github.com/esis-mission/esis-data-2019/releases/download"
    "/metrology-v1.1/esis-2019-metrology.tar"
)
_hash = "sha256:5621162bfef7542610a2ddaf1f7f925964900c08cb3d59da51419752f88242a8"


def _path_directory() -> pathlib.Path:
    """
    Return the directory containing our measurements of the optics.

    They are downloaded from the ``metrology-v1.1`` release of the
    `esis-data-2019 <https://github.com/esis-mission/esis-data-2019/releases/tag/metrology-v1.1>`_
    repository, and unpacked into
    :func:`esis.flights.f1.data._fits._fits._path_cache`, the first time they
    are needed.
    The maps of the primary mirror are in its ``primary`` directory, and the
    maps of the gratings in its ``gratings`` directory.
    """
    _retrieve(
        url=_url,
        known_hash=_hash,
        fname="esis-2019-metrology-v1.1.tar",
        path=_path_cache(),
        extract_dir="metrology-v1.1",
    )
    return _path_cache() / "metrology-v1.1"


def _smooth(
    height: np.ndarray,
    period: float,
    spacing: float,
) -> np.ndarray:
    """
    Filter the structure finer than a period out of a map.

    The map is convolved with a Gaussian which halves the amplitude of a
    ripple of the given period, and divided by the same convolution of where
    it was measured, so that the pixels which were not measured do not pull
    it toward zero near them.

    Parameters
    ----------
    height
        The map, NaN where it was not measured.
    period
        The period of the ripple whose amplitude is halved, in the units of
        ``spacing``.
        Zero leaves the map as it is.
    spacing
        The size of the pixels.

    Returns
    -------
    The filtered map, NaN where ``height`` is.
    """
    measured = np.isfinite(height)

    # A Gaussian whose standard deviation is sigma multiplies the amplitude
    # of a ripple of frequency f by exp(-2 pi^2 sigma^2 f^2).
    sigma = np.sqrt(np.log(2) / 2) / np.pi * period / spacing

    numerator = scipy.ndimage.gaussian_filter(
        input=np.where(measured, height, 0),
        sigma=sigma,
        mode="constant",
    )
    denominator = scipy.ndimage.gaussian_filter(
        input=measured.astype(float),
        sigma=sigma,
        mode="constant",
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=measured,
    )
