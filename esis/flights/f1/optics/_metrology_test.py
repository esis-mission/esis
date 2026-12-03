import pytest
import numpy as np
from . import _metrology


def _ripple(period: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a ripple along the columns of a map, and where it was measured.

    The map is NaN on a disk at its center, as if it were not measured there.

    Parameters
    ----------
    period
        The period of the ripple, in pixels.
    """
    row, column = np.indices((200, 300), dtype=float)
    ripple = np.cos(2 * np.pi * column / period)
    measured = np.hypot(row - 100, column - 150) > 20
    return np.where(measured, ripple, np.nan), measured


def test_smooth_constant() -> None:
    """
    A map which is the same everywhere is left as it is.

    It is left so even beside the pixels which were not measured, since the
    filter is divided by the same filter of where the map was measured.
    """
    _, measured = _ripple(10)
    height = np.where(measured, 3.0, np.nan)
    result = _metrology._smooth(height, period=5, spacing=0.5)
    expected = np.where(measured, 3.0, np.nan)
    assert np.allclose(result, expected, rtol=0, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("period", [10, 20])
def test_smooth_ripple(period: float) -> None:
    """
    A ripple of the period keeps half its amplitude.

    It does so away from the edges of the map and from the pixels which were
    not measured.
    """
    height, measured = _ripple(period)
    result = _metrology._smooth(height, period=period / 2, spacing=0.5)
    interior = (slice(40, 60), slice(40, 260))
    expected = height / 2
    assert np.all(measured[interior])
    assert np.allclose(result[interior], expected[interior], rtol=0, atol=1e-3)
    assert np.array_equal(np.isfinite(result), measured)


def test_smooth_zero() -> None:
    """A period of zero leaves the map as it is."""
    height, _ = _ripple(10)
    result = _metrology._smooth(height, period=0, spacing=0.5)
    assert np.array_equal(result, height, equal_nan=True)
