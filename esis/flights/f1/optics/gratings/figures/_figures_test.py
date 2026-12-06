from collections.abc import Callable
import pathlib
import shutil
import pytest
import numpy as np
import scipy.ndimage
import astropy.units as u
import h5py
import named_arrays as na
import optika
import esis
from ... import _metrology
from . import _figures


def _aperture() -> optika.apertures.AbstractPolygonalAperture:
    """Return the clear aperture of the gratings, as designed."""
    return esis.flights.f1.optics.design(num_distribution=0).grating.surface.aperture


def _corners() -> np.ndarray:
    """Return the corners of the clear aperture of the gratings, in millimeters."""
    aperture = _aperture()
    vertices = aperture.transformation(aperture.vertices)
    vertices = vertices.broadcast_to(vertices.shape)
    return np.stack(
        [
            vertices.x.ndarray.to_value(u.mm),
            vertices.y.ndarray.to_value(u.mm),
        ],
        axis=-1,
    )


def test_figure_measurement() -> None:
    """
    The map of each grating is the height of its surface inside its aperture.

    The map is on a grid in the coordinates of the grating. It was measured
    over most of the clear aperture which the interferograms show, less the
    border at its edge, and piston, tilt, and power are removed from it. What
    is left is a nanometer or two.
    """
    numbers = na.ScalarArray(
        ndarray=np.array(["UBO-16-024", "UBO-16-017", "UBO-16-019", "UBO-16-014"]),
        axes="c",
    )
    figure = _figures.figure_measurement(
        manufacturing_number=numbers,
        aperture=_aperture(),
        axis_x="a",
        axis_y="b",
    )
    assert isinstance(figure, na.FunctionArray)

    position = figure.inputs
    height = figure.outputs
    assert isinstance(position, na.Cartesian2dVectorArray)
    assert height.axes == ("c", "a", "b")
    assert height.unit == u.nm

    spacing = 0.03760814120043994700 * u.mm
    for component, axis in [(position.x, "a"), (position.y, "b")]:
        assert component.axes == (axis,)
        step = component[{axis: slice(1, None)}] - component[{axis: slice(None, -1)}]
        assert np.all(np.isclose(step, spacing, rtol=1e-12, atol=0 * u.mm))

    corners = _corners()
    x = position.x.ndarray.to_value(u.mm)[:, np.newaxis]
    y = position.y.ndarray.to_value(u.mm)[np.newaxis, :]
    # the grid covers the corners of the clear aperture, and no more
    assert x.min() <= corners[:, 0].min() < x.min() + spacing.to_value(u.mm)
    assert x.max() - spacing.to_value(u.mm) < corners[:, 0].max() <= x.max()

    # each map is cut to the clear aperture of its grating, less the border
    vertices = _figures.aperture_measurement(numbers, _aperture())
    measured = np.isfinite(height.ndarray)
    for index in range(numbers.shape["c"]):
        v = vertices[dict(c=index)]
        outline = np.stack(
            [v.x.ndarray.to_value(u.mm), v.y.ndarray.to_value(u.mm)],
            axis=-1,
        )
        distance = _figures._distance(outline, x, y)
        inside = distance <= -_figures._width_edge.to_value(u.mm)
        assert np.all(measured[index] <= inside)
        assert measured[index].sum() / inside.sum() > 0.75

    x_grid, y_grid = np.broadcast_arrays(x, y)
    for h in height.ndarray.to_value(u.nm):
        basis = np.stack([np.ones_like(x_grid), x_grid, y_grid, x_grid**2 + y_grid**2])
        coefficients = [np.nanmean(b * h) for b in basis]
        assert np.allclose(coefficients, 0, atol=1e-9)

    rms = np.sqrt(np.nanmean(np.square(height.ndarray.to_value(u.nm)), axis=(1, 2)))
    assert np.all((1 < rms) & (rms < 2.5))


def test_figure_measurement_filtered() -> None:
    """
    The filter takes the structure finer than its cutoff out of each map.

    It takes out most of a nanometer, and each map covers the same pixels
    as before.
    """
    numbers = na.ScalarArray(
        ndarray=np.array(["UBO-16-024", "UBO-16-017", "UBO-16-019", "UBO-16-014"]),
        axes="c",
    )
    figure = _figures.figure_measurement(numbers, _aperture())
    unfiltered = _figures.figure_measurement(
        manufacturing_number=numbers,
        aperture=_aperture(),
        period_cutoff=0 * u.mm,
    )

    assert np.all(figure.inputs.x == unfiltered.inputs.x)
    assert np.all(figure.inputs.y == unfiltered.inputs.y)
    height = figure.outputs.ndarray.to_value(u.nm)
    height_unfiltered = unfiltered.outputs.ndarray.to_value(u.nm)
    assert np.array_equal(np.isfinite(height), np.isfinite(height_unfiltered))

    removed = height_unfiltered - height
    rms_removed = np.sqrt(np.nanmean(np.square(removed), axis=(1, 2)))
    rms = np.sqrt(np.nanmean(np.square(height), axis=(1, 2)))
    rms_unfiltered = np.sqrt(np.nanmean(np.square(height_unfiltered), axis=(1, 2)))
    assert np.all((0.5 < rms_removed) & (rms_removed < 1.5))
    assert np.all(rms < rms_unfiltered)


def test_figure_measurement_axes() -> None:
    """The maps have the axes of the numbers of the gratings they are maps of."""
    numbers = na.ScalarArray(
        ndarray=np.array([["UBO-16-019", "UBO-16-014"]]),
        axes=("d", "c"),
    )
    figure = _figures.figure_measurement(numbers, _aperture())
    assert figure.outputs.axes == ("d", "c", "grating_x", "grating_y")
    assert figure.outputs.shape == dict(d=1, c=2, grating_x=452, grating_y=463)

    each = _figures.figure_measurement(
        na.ScalarArray(np.array(["UBO-16-014", "UBO-16-019"]), axes="c"),
        _aperture(),
    )
    flipped = each.outputs[dict(c=slice(None, None, -1))].add_axes("d")
    assert np.all(np.isfinite(figure.outputs) == np.isfinite(flipped))
    assert np.all(np.nan_to_num(figure.outputs) == np.nan_to_num(flipped))


def test_aperture_measurement() -> None:
    """
    The clear aperture of each grating is near that of its drawing.

    Its vertices are in the order of those of the drawing, each within half a
    millimeter of its own.
    """
    numbers = na.ScalarArray(
        ndarray=np.array([["UBO-16-024", "UBO-16-017", "UBO-16-019", "UBO-16-014"]]),
        axes=("d", "c"),
    )
    result = _figures.aperture_measurement(numbers, _aperture(), axis_vertex="v")
    assert isinstance(result, na.Cartesian2dVectorArray)
    assert result.x.axes == ("d", "c", "v")
    assert result.y.axes == ("d", "c", "v")
    assert result.shape == dict(d=1, c=4, v=4)

    corners = _corners()
    shift = np.hypot(
        result.x.ndarray.to_value(u.mm) - corners[:, 0],
        result.y.ndarray.to_value(u.mm) - corners[:, 1],
    )
    assert np.all(shift < 0.5)


_measurements = [_figures.figure_measurement, _figures.aperture_measurement]
"""The loaders of the measurements of the gratings."""


@pytest.mark.parametrize(argnames="function", argvalues=_measurements)
def test_measurement_unknown(function: Callable[..., object]) -> None:
    """A grating which was not measured has no measurement."""
    with pytest.raises(ValueError, match="UBO-16-099"):
        function(
            na.ScalarArray(np.array(["UBO-16-099"]), axes="c"),
            _aperture(),
        )


@pytest.mark.parametrize(argnames="function", argvalues=_measurements)
def test_measurement_aperture(function: Callable[..., object]) -> None:
    """The clear aperture of the drawing must be the same for every grating."""
    aperture = _aperture()
    aperture.x_left = na.ScalarArray([1, 2] * u.mm, axes="c")
    with pytest.raises(ValueError, match="that of the drawing, the same for every"):
        function(
            na.ScalarArray(np.array(["UBO-16-014", "UBO-16-019"]), axes="c"),
            aperture,
        )


def _components(
    a: na.FunctionArray | na.Cartesian2dVectorArray,
) -> list[u.Quantity]:
    """Return the arrays which make up the result of a loader."""
    if isinstance(a, na.FunctionArray):
        return _components(a.inputs) + [a.outputs.ndarray]
    return [a.x.ndarray, a.y.ndarray]


@pytest.mark.parametrize(argnames="function", argvalues=_measurements)
def test_measurement_str(
    function: Callable[..., na.FunctionArray | na.Cartesian2dVectorArray],
) -> None:
    """The number of one grating may be given as a string."""
    number = "UBO-16-019"
    result = function(number, _aperture())
    expected = function(na.ScalarArray(np.array([number]), axes="c"), _aperture())
    expected = expected[dict(c=0)]
    assert na.shape(result) == na.shape(expected)
    for r, e in zip(_components(result), _components(expected), strict=True):
        assert np.array_equal(r, e, equal_nan=True)


def test_height_masked(tmp_path: pathlib.Path) -> None:
    """A reference with a masked pixel cannot be subtracted from a map."""
    source = _metrology._path_directory() / "gratings/EUV_014_Confocal_1.h5"
    path = tmp_path / source.name
    shutil.copyfile(source, path)
    with h5py.File(path, "r+") as file:
        reference = file["measurement0/analyzed/opts/refdata/data"]
        reference[0, 0] = np.finfo(np.float32).max
    with pytest.raises(ValueError, match="is masked"):
        _figures._height(path, width_reference=1)


def test_distance() -> None:
    """The distance outside a square, negative inside it."""
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    x = np.array([0, 0.5, 1, 1.5, 0, -3])
    y = np.array([0, 0, 0, 0, -1.25, 0.5])
    result = _figures._distance(corners, x, y)
    assert np.allclose(result, [-1, -0.5, 0, 0.5, 0.25, 2], rtol=0, atol=1e-15)


_spacing = 0.0376
"""The size of the pixels of the synthetic interferograms, in millimeters."""


def _interferogram(
    params: tuple[float, float, float],
    corners: None | np.ndarray = None,
) -> np.ndarray:
    """
    Return a synthetic interferogram.

    The clear aperture is a bright trapezoid on a speckled background.

    Parameters
    ----------
    params
        The column and the row of the origin of the grating, and the angle,
        in radians, by which the grating is turned.
    corners
        The corners of the trapezoid, in millimeters, in order around it.
        By default, those of the clear aperture.
    """
    if corners is None:
        corners = _corners()
    spacing = _spacing
    shape = (1004, 999)
    row, column = np.indices(shape)

    # the position of each pixel on the grating, inverting _figures._pixel
    column0, row0, angle = params
    dc = (column - column0) * spacing
    dr = (row - row0) * spacing
    cos, sin = np.cos(angle), np.sin(angle)
    x = cos * dr + sin * dc
    y = -sin * dr + cos * dc
    distance = _figures._distance(corners, x, y)

    rng = np.random.default_rng(42)
    face = 0.5 * (1 - np.tanh(distance / (2 * spacing)))
    intensity = 250 + 700 * face + 50 * rng.standard_normal(shape)
    return scipy.ndimage.gaussian_filter(intensity, 1)


_params = [
    (500.0, 480.0, 0.0),
    (463.25, 517.75, np.deg2rad(2.3)),
    (540.5, 455.5, np.deg2rad(-1.4)),
]
"""
Where the grating is in each synthetic interferogram.

The column and the row of its origin, and the angle, in radians, by which it
is turned.
"""


@pytest.mark.parametrize(
    argnames="params",
    argvalues=_params,
)
def test_register(params: tuple[float, float, float]) -> None:
    """
    The clear aperture is found in a synthetic interferogram.

    It is found to within a tenth of a pixel and a hundredth of a degree.
    """
    result = _figures._register(_interferogram(params), _corners(), _spacing)
    assert np.allclose(result[:2], params[:2], rtol=0, atol=0.1)
    assert np.isclose(result[2], params[2], rtol=0, atol=np.deg2rad(0.01))


def test_register_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit which runs out of iterations has not found the clear aperture."""
    monkeypatch.setattr(_figures, "_iterations_max", 1)
    intensity = _interferogram((500.0, 480.0, 0.0))
    with pytest.raises(RuntimeError, match="not found"):
        _figures._register(intensity, _corners(), _spacing)


def _corners_moved() -> np.ndarray:
    """
    Return the corners of a trapezoid a little unlike the clear aperture.

    Its sides lean in toward its wide edge, by different amounts, and its wide
    edge is moved in and turned.
    """
    result = _corners()
    result[1] += [-0.08, -0.3]
    result[2] += [-0.15, 0.05]
    return result


def test_fit_outline() -> None:
    """
    The edges of a trapezoid unlike the clear aperture are found.

    Its corners are found to within a hundredth of a millimeter, about a
    quarter of a pixel.
    """
    corners = _corners_moved()
    interferograms = [
        (_interferogram(params, corners), _spacing, np.array(params))
        for params in _params
    ]
    result = _figures._fit_outline(interferograms, _corners())
    assert np.allclose(result, corners, rtol=0, atol=0.01)


def test_fit_outline_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit which runs out of iterations has not found the edges."""
    monkeypatch.setattr(_figures, "_iterations_max", 1)
    params = _params[0]
    interferograms = [(_interferogram(params), _spacing, np.array(params))]
    with pytest.raises(RuntimeError, match="edges of the clear aperture"):
        _figures._fit_outline(interferograms, _corners())
