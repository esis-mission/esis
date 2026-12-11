import math
import numpy as np
import astropy.units as u
import named_arrays as na

__all__ = [
    "frames",
]

_tolerance = 1e-9
"""
How far the middle of a cell may be from an edge of a rectangle and still be
taken to lie on it, as a fraction of the shorter step of the grid of the scene.
"""


def _matrix(
    step_x: na.AbstractCartesian2dVectorArray,
    step_y: na.AbstractCartesian2dVectorArray,
) -> na.Cartesian2dMatrixArray:
    """
    Return the matrix whose columns are the steps of a grid along its two axes.

    Parameters
    ----------
    step_x
        The step from one vertex to the next along the first axis.
    step_y
        The step from one vertex to the next along the second axis.
    """
    return na.Cartesian2dMatrixArray(
        x=na.Cartesian2dVectorArray(step_x.x, step_y.x),
        y=na.Cartesian2dVectorArray(step_x.y, step_y.y),
    )


def _index(
    position: na.AbstractCartesian2dVectorArray,
    origin: na.AbstractCartesian2dVectorArray,
    step_x: na.AbstractCartesian2dVectorArray,
    step_y: na.AbstractCartesian2dVectorArray,
) -> na.Cartesian2dVectorArray:
    """
    Return the indices of the vertex which a linear fit of a grid puts somewhere.

    The indices along the first and second axes of the grid are the
    :math:`x` and :math:`y` components of the result.
    They are not rounded, so they can lie between vertices and beyond the grid.

    Parameters
    ----------
    position
        The position to find the indices of.
    origin
        The position of the first vertex.
    step_x
        The step from one vertex to the next along the first axis.
    step_y
        The step from one vertex to the next along the second axis.
    """
    index = _matrix(step_x, step_y).inverse @ (position - origin)
    if na.unit(index) is not None:
        index = index.to(u.dimensionless_unscaled)
    return index.value


def _affine(
    position: na.AbstractCartesian2dVectorArray,
    axis_x: str,
    axis_y: str,
) -> tuple[
    na.AbstractCartesian2dVectorArray,
    na.AbstractCartesian2dVectorArray,
    na.AbstractCartesian2dVectorArray,
    float,
]:
    """
    Fit the positions of the vertices of a grid with a linear function of their indices.

    Returns the position of the first vertex, the step from one vertex to the
    next along each axis, and how far the grid strays from the fit:
    the largest difference between an index of a vertex and the index which
    the fit gives to its position.

    Parameters
    ----------
    position
        The positions of the vertices of the grid.
    axis_x
        The logical axis of the grid along which the first step is taken.
    axis_y
        The logical axis of the grid along which the second step is taken.
    """
    axes = (axis_x, axis_y)
    index_x = na.arange(0, position.shape[axis_x], axis=axis_x)
    index_y = na.arange(0, position.shape[axis_y], axis=axis_y)
    # over a whole rectangle of indices, the two indices are uncorrelated,
    # so the least-squares step along each axis is fitted on its own
    deviation_x = index_x - index_x.mean()
    deviation_y = index_y - index_y.mean()
    mean = position.mean(axes)
    step_x = ((position - mean) * deviation_x).mean(axes) / (deviation_x**2).mean()
    step_y = ((position - mean) * deviation_y).mean(axes) / (deviation_y**2).mean()
    origin = mean - step_x * index_x.mean() - step_y * index_y.mean()
    index = _index(position, origin, step_x, step_y)
    residual = np.maximum(np.abs(index.x - index_x), np.abs(index.y - index_y))
    return origin, step_x, step_y, float(residual.max().ndarray)


def frames(
    scene: na.FunctionArray[na.AbstractPositionalVectorArray, na.AbstractScalar],
    size: u.Quantity | na.AbstractCartesian2dVectorArray,
    center: None | na.AbstractCartesian2dVectorArray = None,
    angle: u.Quantity | na.AbstractScalar = 0 * u.deg,
    mirror: bool | na.AbstractScalar = False,
    axis_detector_x: str = "detector_x",
    axis_detector_y: str = "detector_y",
) -> na.FunctionArray[na.AbstractPositionalVectorArray, na.AbstractScalar]:
    """
    Cut a scene into frames of a given size, each moved, rotated, or mirrored.

    Each frame is the part of the scene inside a rectangle of the sky:
    the place of the scene at `center` is moved to the origin,
    the scene is mirrored, if asked to, by reversing its :math:`x` coordinate,
    then rotated counterclockwise by `angle`,
    and the frame is what lies inside the rectangle of the given size
    centered on the origin.

    Only the positions of the cells of the scene are moved,
    so their values are never resampled and the frames keep the resolution
    of the scene.
    Each frame holds the cells of the scene near the rectangle,
    the same number for every frame:
    a cell whose middle lies outside the rectangle is zero,
    since nothing outside the frame is seen,
    and a cell beyond the edge of the scene but inside the rectangle
    is not a number (NaN), since the scene did not observe it.
    The cells beyond the edge of the scene continue its grid.
    A cell whose middle lies on an edge of the rectangle is inside it only if
    that edge is the left or the bottom one,
    so that whether it is inside is not left to the rounding of the rotation.

    The frames are along the axes of `center`, `angle`, and `mirror`,
    which broadcast against one another,
    so that one call can cut a scene into many frames.
    The scene can be any synthetic scene whose positions vary along
    two of its axes, such as those of
    :func:`~esis.data.synth.scene_sumer_observation`
    or :func:`~esis.data.synth.scene_iris`, and need not be observed by ESIS-I.
    The frames are a :class:`named_arrays.FunctionArray` of the inputs and the
    outputs of the scene alone:
    the fields of a subclass, such as the exposure time of each raster step
    of an observation by SUMER, are laid out on the cells of the scene and not
    of the frames, so they are left behind.

    Parameters
    ----------
    scene
        The scene to cut,
        whose inputs give the positions of the vertices of its cells.
        The grid of the positions need not be regular,
        but the further it is from a linear function of the indices of the
        vertices, the more cells each frame holds,
        since the cells near each rectangle are found from a linear fit.
        Every other input which varies along the two axes of the cells
        is given on either the cells or their vertices,
        and is carried along with them.
    size
        The width and height of the rectangle of each frame.
        If a scalar, the rectangle is a square.
    center
        The place of the scene which goes to the middle of each frame.
        If :obj:`None`, the middle of the grid of the scene.
    angle
        The angle by which the scene is rotated counterclockwise,
        after it is mirrored.
    mirror
        Whether to mirror the scene, by reversing its :math:`x` coordinate,
        before it is rotated.
    axis_detector_x
        The logical axis of the scene along which its :math:`x` coordinate
        mostly changes.
    axis_detector_y
        The logical axis of the scene along which its :math:`y` coordinate
        mostly changes.

    Raises
    ------
    ValueError
        If the positions of the scene are not one more than its cells along
        each axis,
        if an input which varies along an axis of the cells is neither the
        number of cells nor the number of vertices along it,
        or if the middle of no cell lies inside the rectangle of a frame.

    Examples
    --------
    Cut the pass of SUMER held out for testing into four frames of 86
    arcseconds, each rotated by a different angle and two of them mirrored,
    and plot the sum of the spectral radiance of each over velocity.

    .. jupyter-execute::

        import numpy as np
        import astropy.units as u
        import astropy.visualization
        import named_arrays as na
        import esis

        scene = esis.flights.f1.data.synth.scene_sumer("1996-09-16T16:07")

        size = 86 * u.arcsec
        axis_frame = "frame"
        result = esis.data.synth.frames(
            scene=scene,
            size=size,
            angle=na.ScalarArray([0, 30, 60, 90] * u.deg, axes=axis_frame),
            mirror=na.ScalarArray(np.array([0, 1, 0, 1], dtype=bool), axes=axis_frame),
        )

        total = result.outputs.sum(scene.axis_wavelength)

        with astropy.visualization.quantity_support():
            fig, ax = na.plt.subplots(
                axis_cols=axis_frame,
                ncols=result.shape[axis_frame],
                sharex=True,
                sharey=True,
                figsize=(10, 3),
                constrained_layout=True,
            )
            na.plt.pcolormesh(
                result.inputs.position,
                C=total.value,
                ax=ax,
            )
            na.plt.set_xlim(-size / 2, size / 2, ax=ax)
            na.plt.set_ylim(-size / 2, size / 2, ax=ax)
            na.plt.set_aspect("equal", ax=ax)
    """
    axis_x = axis_detector_x
    axis_y = axis_detector_y
    axes = (axis_x, axis_y)

    inputs = scene.inputs
    outputs = scene.outputs
    position = inputs.position
    num = {axis_x: outputs.shape[axis_x], axis_y: outputs.shape[axis_y]}

    shape = position.shape
    for axis in axes:
        if shape.get(axis) != num[axis] + 1:
            raise ValueError(
                f"The positions of the scene must be those of the vertices of "
                f"its cells, {num[axis] + 1} along {axis!r}, "
                f"but there are {shape.get(axis)}."
            )

    if not isinstance(size, na.AbstractCartesian2dVectorArray):
        size = na.Cartesian2dVectorArray(size, size)
    angle = na.as_named_array(angle)
    mirror = na.as_named_array(mirror)

    origin, step_x, step_y, residual = _affine(position, axis_x, axis_y)
    if center is None:
        center = origin + step_x * num[axis_x] / 2 + step_y * num[axis_y] / 2
    if na.unit(position) is not None:
        unit = na.unit_normalized(position)
        center = center.to(unit)
        size = size.to(unit)

    # the scene is mirrored, then rotated
    reflection = na.Cartesian2dMatrixArray(
        x=na.Cartesian2dVectorArray(np.where(mirror, -1, 1), 0),
        y=na.Cartesian2dVectorArray(0, 1),
    )
    transformation = na.Cartesian2dRotationMatrixArray(angle) @ reflection

    # the corners of each rectangle, carried back into the scene
    corner = na.Cartesian2dVectorArray(
        x=(2 * na.arange(0, 2, axis="_corner_x") - 1) * size.x / 2,
        y=(2 * na.arange(0, 2, axis="_corner_y") - 1) * size.y / 2,
    )
    corner = center + transformation.inverse @ corner
    # the product with a matrix skips its zeros, so without a rotation each
    # index may not vary along both axes of the corners
    index_corner = _index(corner, origin, step_x, step_y).broadcasted

    # the cells around each rectangle, the same number for every frame,
    # with a margin for how far the grid strays from the fit:
    # a cell inside a rectangle is never more than that from where the fit
    # puts it, so it is always within the margin
    margin = math.ceil(residual) + 1
    axes_corner = ("_corner_x", "_corner_y")
    start_x = np.floor(index_corner.x.min(axes_corner)).astype(int) - margin
    start_y = np.floor(index_corner.y.min(axes_corner)).astype(int) - margin
    stop_x = np.ceil(index_corner.x.max(axes_corner)).astype(int) + margin
    stop_y = np.ceil(index_corner.y.max(axes_corner)).astype(int) + margin
    num_frame_x = int((stop_x - start_x).max().ndarray)
    num_frame_y = int((stop_y - start_y).max().ndarray)
    # a frame which needs fewer cells has the spare ones split between its
    # two sides
    start_x = start_x - (num_frame_x - (stop_x - start_x)) // 2
    start_y = start_y - (num_frame_y - (stop_y - start_y)) // 2

    # the indices of the vertices of the scene which become those of each
    # frame, where a mirrored frame takes them in reverse order, so that its
    # cells are not turned inside out
    vertex_x = na.arange(0, num_frame_x + 1, axis=axis_x)
    vertex_y = na.arange(0, num_frame_y + 1, axis=axis_y)
    vertex = {
        axis_x: np.where(mirror, start_x + num_frame_x - vertex_x, start_x + vertex_x),
        axis_y: start_y + vertex_y,
    }
    vertex_clipped = {axis: np.clip(vertex[axis], 0, num[axis]) for axis in axes}

    # the vertices beyond the edge of the scene continue its grid
    position = position[vertex_clipped]
    position = position + (vertex[axis_x] - vertex_clipped[axis_x]) * step_x
    position = position + (vertex[axis_y] - vertex_clipped[axis_y]) * step_y
    position = transformation @ (position - center)

    middle = position.cell_centers(axes)
    half = size / 2
    tolerance = _tolerance * np.minimum(step_x.length, step_y.length)
    inside = (
        (-half.x - tolerance <= middle.x)
        & (middle.x < half.x - tolerance)
        & (-half.y - tolerance <= middle.y)
        & (middle.y < half.y - tolerance)
    )
    if not np.all(inside.any(axes)):
        raise ValueError(
            "The middle of no cell of the scene lies inside the rectangle "
            "of a frame, so the frame is empty."
        )

    # the cells which are outside every rectangle are left out
    cells = dict()
    vertices = dict()
    for axis in axes:
        lit = inside.any(tuple(a for a in inside.shape if a != axis))
        index_lit = na.arange(0, lit.shape[axis], axis=axis)
        start = int(np.where(lit, index_lit, lit.shape[axis]).min().ndarray)
        stop = int(np.where(lit, index_lit, -1).max().ndarray) + 1
        cells[axis] = slice(start, stop)
        vertices[axis] = slice(start, stop + 1)
    inside = inside[cells]
    position = position[vertices]
    vertex = {axis: vertex[axis][vertices] for axis in axes}
    vertex_clipped = {axis: vertex_clipped[axis][vertices] for axis in axes}

    # each cell of a frame is the cell of the scene between its two vertices,
    # whose index is the lesser of theirs
    cell = {
        axis: np.minimum(
            vertex[axis][{axis: slice(None, ~0)}],
            vertex[axis][{axis: slice(1, None)}],
        )
        for axis in axes
    }
    cell_clipped = {axis: np.clip(cell[axis], 0, num[axis] - 1) for axis in axes}

    unit = na.unit(outputs)
    nan = np.nan if unit is None else np.nan * unit
    zero = 0 if unit is None else 0 * unit
    observed = (cell[axis_x] == cell_clipped[axis_x]) & (
        cell[axis_y] == cell_clipped[axis_y]
    )
    # the values are gathered once and filled in place, so that no second
    # copy of every frame is made
    values = outputs[cell_clipped]
    values[~inside] = zero
    values[inside & ~observed] = nan

    # the other inputs which vary across the scene, such as the time of each
    # raster step, are taken from the nearest cell or vertex of the scene
    components = dict(position=position)
    for name, component in inputs.components.items():
        if name == "position":
            continue
        shape = na.shape(component)
        indices = dict()
        for axis in axes:
            if axis not in shape:
                continue
            if shape[axis] == num[axis]:
                indices[axis] = cell_clipped[axis]
            elif shape[axis] == num[axis] + 1:
                indices[axis] = vertex_clipped[axis]
            else:
                raise ValueError(
                    f"The input {name!r} of the scene has {shape[axis]} "
                    f"elements along {axis!r}, which is neither the number of "
                    f"its cells, {num[axis]}, nor of their vertices, "
                    f"{num[axis] + 1}."
                )
        if indices:
            component = component[indices]
        components[name] = component

    return na.FunctionArray(
        inputs=inputs.replace(**components),
        outputs=values,
    )
