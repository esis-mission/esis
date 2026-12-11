import pytest
import numpy as np
import astropy.units as u
import astropy.time
import named_arrays as na
import esis
from esis.data.synth._frames._frames import _tolerance

_axis_x = "detector_x"
"""The logical axis of the scenes along the :math:`x` coordinate."""

_axis_y = "detector_y"
"""The logical axis of the scenes along the :math:`y` coordinate."""

_axis_velocity = "velocity"
"""The logical axis of the scenes along the velocity."""

_axis_frame = "frame"
"""The logical axis of the frames."""

_axes = (_axis_x, _axis_y, _axis_velocity)
"""The logical axes of the outputs of the scenes."""

_num_x = 20
"""The number of cells of the scenes along :math:`x`."""

_num_y = 16
"""The number of cells of the scenes along :math:`y`."""

_num_velocity = 3
"""The number of bins of velocity of the scenes."""

_step = 1 * u.arcsec
"""The width of the cells of the scenes."""

_time_start = astropy.time.Time("2026-01-01")
"""The time of the first raster step of the scenes."""


def _scene(
    tilt: u.Quantity = 0 * u.deg,
    offset: na.AbstractCartesian2dVectorArray = na.Cartesian2dVectorArray() * u.arcsec,
    bend: float = 0,
    num_time: int = _num_x + 1,
) -> na.FunctionArray:
    """
    Return a scene whose values number its cells.

    The value of the cell with indices :math:`i, j, k` is
    :math:`100 i + j + 1 + 0.1 k`, in watts, so that no cell is zero,
    and each raster step along :math:`x` has a time,
    a minute after the one before.

    Parameters
    ----------
    tilt
        The angle by which the grid is turned counterclockwise.
    offset
        The position of the middle of the grid.
    bend
        How far the grid is bent away from a regular one:
        each vertex is moved along :math:`x` by this times the square of its
        :math:`y` coordinate, divided by the width of a cell.
    num_time
        The number of times along :math:`x`,
        one more than the cells for a time at each vertex,
        or the same as the cells for a time at each cell.
    """
    x = na.linspace(-_num_x / 2, _num_x / 2, axis=_axis_x, num=_num_x + 1) * _step
    y = na.linspace(-_num_y / 2, _num_y / 2, axis=_axis_y, num=_num_y + 1) * _step
    x = x + bend * y**2 / _step
    cos = np.cos(tilt)
    sin = np.sin(tilt)
    position = na.Cartesian2dVectorArray(
        x=cos * x - sin * y,
        y=sin * x + cos * y,
    )
    # an astropy time cannot be added to a named array of durations
    time = na.ScalarArray(_time_start + np.arange(num_time) * u.min, axes=_axis_x)
    inputs = na.TemporalDopplerPositionalVectorArray(
        time=time,
        wavelength=na.linspace(629, 631, axis=_axis_velocity, num=_num_velocity + 1)
        * u.AA,
        wavelength_rest=630 * u.AA,
        position=position + offset,
    )
    i = na.arange(0, _num_x, axis=_axis_x)
    j = na.arange(0, _num_y, axis=_axis_y)
    k = na.arange(0, _num_velocity, axis=_axis_velocity)
    outputs = (100 * i + j + 1 + 0.1 * k) * u.W
    return na.FunctionArray(inputs, outputs)


def _plain(
    array: na.AbstractScalar,
    shape: dict[str, int],
    unit: u.UnitBase = u.arcsec,
) -> np.ndarray:
    """
    Return an array broadcast to a shape, as a plain array in a unit.

    Parameters
    ----------
    array
        The array.
    shape
        The shape to broadcast it to, whose axes are taken in order.
    unit
        The unit of the plain array.
    """
    array = na.broadcast_to(array, shape)
    return array.ndarray_aligned(tuple(shape)).to_value(unit)


def _values(frame: na.FunctionArray) -> np.ndarray:
    """
    Return the values of one frame, as a plain array in watts.

    Parameters
    ----------
    frame
        One frame of :func:`esis.data.synth.frames`.
    """
    return frame.outputs.ndarray_aligned(_axes).to_value(u.W)


def _indices(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the indices of the cells of :func:`_scene` which some values came from.

    Parameters
    ----------
    value
        Values of the first bin of velocity of :func:`_scene`.
    """
    number = np.round(value).astype(int) - 1
    return number // 100, number % 100


def _minutes(frame: na.FunctionArray) -> np.ndarray:
    """
    Return the times of one frame along :math:`x`, in minutes after the first.

    Parameters
    ----------
    frame
        One frame of :func:`esis.data.synth.frames`.
    """
    time = frame.inputs.time.ndarray
    return np.round((time - _time_start).to_value(u.min)).astype(int)


def _cells(frame: na.FunctionArray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Return the corners and the times of each cell of a frame inside its rectangle.

    The cells are keyed by their value in the first bin of velocity,
    which names the cell of :func:`_scene` they came from.

    Parameters
    ----------
    frame
        One frame of :func:`esis.data.synth.frames`,
        whose times are at the vertices.
    """
    values = _values(frame)[..., 0]
    position = frame.inputs.position
    shape = na.shape_broadcasted(position.x, position.y)
    x = _plain(position.x, shape)
    y = _plain(position.y, shape)
    minutes = _minutes(frame)
    result = dict()
    for a, b in zip(*np.nonzero(values != 0)):
        corners = np.stack([x[a : a + 2, b : b + 2], y[a : a + 2, b : b + 2]])
        result[int(np.round(values[a, b]))] = (corners, minutes[a : a + 2])
    return result


def _expected(
    scene: na.FunctionArray,
    size: na.AbstractCartesian2dVectorArray,
    center: na.AbstractCartesian2dVectorArray,
    angle: u.Quantity,
    mirror: bool,
) -> tuple[na.AbstractCartesian2dVectorArray, na.AbstractScalar]:
    """
    Move every cell of a scene to where a frame puts it, and say which are inside.

    Returns the positions of the vertices in the frame, as
    :func:`esis.data.synth.frames` defines them, and whether the middle of
    each cell lies inside the rectangle of the frame.

    Parameters
    ----------
    scene
        The scene.
    size
        The width and height of the rectangle of the frame.
    center
        The place of the scene which goes to the middle of the frame.
    angle
        The angle by which the scene is rotated.
    mirror
        Whether the scene is mirrored before it is rotated.
    """
    d = scene.inputs.position - center
    dx = -d.x if mirror else d.x
    position = na.Cartesian2dVectorArray(
        x=np.cos(angle) * dx - np.sin(angle) * d.y,
        y=np.sin(angle) * dx + np.cos(angle) * d.y,
    )
    middle = position.cell_centers((_axis_x, _axis_y))
    half = size / 2
    tolerance = _tolerance * _step
    inside = (
        (-half.x - tolerance <= middle.x)
        & (middle.x < half.x - tolerance)
        & (-half.y - tolerance <= middle.y)
        & (middle.y < half.y - tolerance)
    )
    return position, inside


def test_frames_block() -> None:
    """An unrotated frame on the edges of cells is a block of the scene."""
    scene = _scene()
    center = na.Cartesian2dVectorArray(1, 2) * u.arcsec
    result = esis.data.synth.frames(
        scene=scene,
        size=na.Cartesian2dVectorArray(6, 4) * u.arcsec,
        center=center,
    )
    block = {_axis_x: slice(8, 14), _axis_y: slice(8, 12)}
    assert np.all(result.outputs == scene.outputs[block])
    vertices = {_axis_x: slice(8, 15), _axis_y: slice(8, 13)}
    assert np.allclose(result.inputs.position, scene.inputs.position[vertices] - center)
    assert np.all(result.inputs.time == scene.inputs.time[vertices])
    assert np.all(result.inputs.wavelength == scene.inputs.wavelength)


@pytest.mark.parametrize("mirror", [False, True])
def test_frames_edge(mirror: bool) -> None:
    """
    The part of a frame beyond the edge of the scene is not a number.

    Parameters
    ----------
    mirror
        Whether the frame is mirrored.
    """
    scene = _scene()
    result = esis.data.synth.frames(
        scene=scene,
        size=8 * u.arcsec,
        center=na.Cartesian2dVectorArray(8, 0) * u.arcsec,
        mirror=mirror,
    )
    values = _values(result)
    position = result.inputs.position
    shape = na.shape_broadcasted(position.x, position.y)
    x = _plain(position.x, shape)
    middle = (x[1:, 0] + x[:-1, 0]) / 2
    # the edge of the scene, 2 arcseconds right of the center,
    # is 2 arcseconds left of it in a mirrored frame
    beyond = middle < -2 if mirror else middle > 2
    assert values.shape == (8, 8, _num_velocity)
    assert np.any(beyond)
    assert np.all(np.isnan(values[beyond]))
    assert np.all(np.isfinite(values[~beyond]))
    # the grid continues past the edge
    assert np.allclose(np.diff(x, axis=0), _step.to_value(u.arcsec))
    # the time of a vertex beyond the edge is that of the last vertex
    minutes = _minutes(result)
    beyond_vertex = minutes[:1] if mirror else minutes[-1:]
    assert np.all(beyond_vertex == _num_x)


@pytest.mark.parametrize(
    argnames="tilt,offset,bend",
    argvalues=[
        (0 * u.deg, na.Cartesian2dVectorArray() * u.arcsec, 0),
        (10 * u.deg, na.Cartesian2dVectorArray(-300, 120) * u.arcsec, 0),
        (10 * u.deg, na.Cartesian2dVectorArray(-300, 120) * u.arcsec, 0.05),
    ],
)
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("angle", [0, 37, 90, 211] * u.deg)
def test_frames(
    tilt: u.Quantity,
    offset: na.AbstractCartesian2dVectorArray,
    bend: float,
    mirror: bool,
    angle: u.Quantity,
) -> None:
    """
    Check that each cell inside the rectangle, and no other, is in the frame once.

    Each is where the frame should put it, with its corners in order.

    Parameters
    ----------
    tilt
        The angle by which the grid of the scene is turned.
    offset
        The position of the middle of the grid of the scene.
    bend
        How far the grid of the scene is bent away from a regular one.
    mirror
        Whether the frame is mirrored.
    angle
        The angle by which the frame is rotated.
    """
    scene = _scene(tilt=tilt, offset=offset, bend=bend)
    size = na.Cartesian2dVectorArray(7, 5) * u.arcsec
    center = offset + na.Cartesian2dVectorArray(1.3, -0.6) * u.arcsec
    result = esis.data.synth.frames(
        scene=scene,
        size=size,
        center=center,
        angle=angle,
        mirror=mirror,
    )
    position, inside = _expected(scene, size, center, angle, mirror)

    values = _values(result)
    lit = values[..., 0] != 0
    assert np.all(np.isfinite(values))

    # the cells in the frame are the cells inside the rectangle
    i, j = _indices(values[..., 0][lit])
    expected = inside.ndarray_aligned((_axis_x, _axis_y))
    assert len(i) == expected.sum()
    assert np.all(expected[i, j])
    assert len(set(zip(i.tolist(), j.tolist()))) == len(i)
    assert np.allclose(values[lit], _values(scene)[i, j])

    # each of them is where the frame puts it, with its corners in order
    corners = result.inputs.position
    shape = na.shape_broadcasted(corners.x, corners.y)
    shape_moved = na.shape_broadcasted(position.x, position.y)
    x = _plain(corners.x, shape)
    y = _plain(corners.y, shape)
    x_moved = _plain(position.x, shape_moved)
    y_moved = _plain(position.y, shape_moved)
    a, b = np.nonzero(lit)
    for da, db in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        if mirror:
            di = 1 - da
        else:
            di = da
        assert np.allclose(x[a + da, b + db], x_moved[i + di, j + db])
        assert np.allclose(y[a + da, b + db], y_moved[i + di, j + db])


def test_frames_along_axis() -> None:
    """Frames along an axis hold the cells, corners, and times of single frames."""
    scene = _scene(tilt=5 * u.deg)
    size = 6 * u.arcsec
    center = na.Cartesian2dVectorArray(
        x=na.ScalarArray([0, 3, -2] * u.arcsec, axes=_axis_frame),
        y=na.ScalarArray([0, 1, 2] * u.arcsec, axes=_axis_frame),
    )
    angle = na.ScalarArray([0, 45, 120] * u.deg, axes=_axis_frame)
    mirror = na.ScalarArray(np.array([False, True, True]), axes=_axis_frame)
    result = esis.data.synth.frames(
        scene=scene,
        size=size,
        center=center,
        angle=angle,
        mirror=mirror,
    )
    assert result.outputs.shape[_axis_frame] == 3
    for k in range(3):
        index = {_axis_frame: k}
        single = esis.data.synth.frames(
            scene=scene,
            size=size,
            center=center[index],
            angle=angle[index],
            mirror=bool(mirror[index].ndarray),
        )
        cells = _cells(result[index])
        cells_single = _cells(single)
        assert len(cells) > 0
        assert cells.keys() == cells_single.keys()
        for key in cells:
            corners, minutes = cells[key]
            corners_single, minutes_single = cells_single[key]
            assert np.allclose(corners, corners_single)
            assert np.all(minutes == minutes_single)


def test_frames_center() -> None:
    """Without a center, the frame is in the middle of the scene."""
    scene = _scene(offset=na.Cartesian2dVectorArray(40, -20) * u.arcsec)
    result = esis.data.synth.frames(scene=scene, size=4 * u.arcsec)
    expected = scene.outputs[{_axis_x: slice(8, 12), _axis_y: slice(6, 10)}]
    assert np.all(result.outputs == expected)


def test_frames_center_unit() -> None:
    """A center in another unit from the scene gives the same frame."""
    scene = _scene()
    center = na.Cartesian2dVectorArray(1.3, -0.6) * u.arcsec
    kwargs = dict(scene=scene, size=7 * u.arcsec, angle=37 * u.deg)
    expected = esis.data.synth.frames(center=center, **kwargs)
    result = esis.data.synth.frames(center=center.to(u.arcmin), **kwargs)
    assert np.all(result.outputs == expected.outputs)
    assert np.allclose(result.inputs.position, expected.inputs.position)


def test_frames_edge_rule() -> None:
    """
    A frame keeps the same number of cells at every quarter turn.

    The middles of the cells along the edges of the rectangle lie on its
    edges, so this holds only if the rounding of the rotation does not decide
    which of them are inside.
    """
    scene = _scene()
    center = na.Cartesian2dVectorArray(0.5, 0.5) * u.arcsec
    cells = dict()
    for angle in [0, 90, 180, 270, 360]:
        result = esis.data.synth.frames(
            scene=scene,
            size=6 * u.arcsec,
            center=center,
            angle=angle * u.deg,
        )
        values = _values(result)[..., 0]
        cells[angle] = set(np.round(values[values != 0]).astype(int).tolist())
        assert len(cells[angle]) == 6 * 6
    assert cells[0] == cells[360]


@pytest.mark.parametrize("mirror", [False, True])
def test_frames_input_on_cells(mirror: bool) -> None:
    """
    An input given on the cells of the scene, not its vertices, follows the cells.

    Parameters
    ----------
    mirror
        Whether the frame is mirrored.
    """
    scene = _scene(num_time=_num_x)
    result = esis.data.synth.frames(
        scene=scene,
        size=6 * u.arcsec,
        center=na.Cartesian2dVectorArray(1.3, -0.6) * u.arcsec,
        angle=30 * u.deg,
        mirror=mirror,
    )
    values = _values(result)[..., 0]
    minutes = _minutes(result)
    assert minutes.shape == (values.shape[0],)
    a, b = np.nonzero(values != 0)
    i, j = _indices(values[a, b])
    assert len(i) > 0
    assert np.all(minutes[a] == i)


def test_frames_unitless() -> None:
    """The values of the scene need no unit."""
    scene = _scene()
    scene = na.FunctionArray(scene.inputs, scene.outputs.to_value(u.W))
    result = esis.data.synth.frames(
        scene=scene,
        size=8 * u.arcsec,
        center=na.Cartesian2dVectorArray(8, 0) * u.arcsec,
        angle=20 * u.deg,
    )
    values = result.outputs.ndarray
    assert np.any(np.isnan(values))
    assert np.any(values == 0)


@pytest.mark.parametrize(
    argnames="scene,size",
    argvalues=[
        pytest.param(
            na.FunctionArray(
                inputs=_scene().inputs.replace(
                    position=_scene().inputs.position.cell_centers((_axis_x, _axis_y)),
                ),
                outputs=_scene().outputs,
            ),
            6 * u.arcsec,
            id="positions-on-cells",
        ),
        pytest.param(_scene(num_time=_num_x + 2), 6 * u.arcsec, id="time-too-long"),
        pytest.param(_scene(), 0.5 * u.arcsec, id="empty"),
    ],
)
def test_frames_error(scene: na.FunctionArray, size: u.Quantity) -> None:
    """
    A scene whose inputs do not fit its cells, or an empty frame, is refused.

    Parameters
    ----------
    scene
        The scene to cut.
    size
        The width and height of the rectangle of the frame.
    """
    with pytest.raises(ValueError):
        esis.data.synth.frames(
            scene=scene,
            size=size,
            center=na.Cartesian2dVectorArray(0, 0) * u.arcsec,
        )
