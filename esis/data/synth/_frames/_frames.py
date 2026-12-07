import numpy as np
import astropy.units as u
import named_arrays as na

__all__ = [
    "frames",
]


def _affine(
    position: na.AbstractCartesian2dVectorArray,
    axis_x: str,
    axis_y: str,
) -> tuple[
    na.AbstractCartesian2dVectorArray,
    na.AbstractCartesian2dVectorArray,
    na.AbstractCartesian2dVectorArray,
    na.AbstractScalar,
]:
    """
    Fit the positions of the vertices of a grid with a linear function of their indices.

    Returns the position of the first vertex, the step from one vertex to the
    next along each axis, and the largest distance of a vertex from the fit,
    as a number of the shorter of the two steps.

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
    fit = origin + step_x * index_x + step_y * index_y
    step = np.minimum(step_x.length, step_y.length)
    residual = ((position - fit).length / step).max(axes)
    return origin, step_x, step_y, residual


def _index(
    position: na.AbstractCartesian2dVectorArray,
    origin: na.AbstractCartesian2dVectorArray,
    step_x: na.AbstractCartesian2dVectorArray,
    step_y: na.AbstractCartesian2dVectorArray,
) -> tuple[na.AbstractScalar, na.AbstractScalar]:
    """
    Return the indices of the vertex which the fit of :func:`_affine` puts somewhere.

    The indices are not rounded, so they can lie between vertices and beyond
    the grid.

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
    d = position - origin
    determinant = step_x.x * step_y.y - step_x.y * step_y.x
    index_x = (d.x * step_y.y - d.y * step_y.x) / determinant
    index_y = (step_x.x * d.y - step_x.y * d.x) / determinant
    return index_x, index_y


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

    The frames are along the axes of `center`, `angle`, and `mirror`,
    which broadcast against one another,
    so that one call can cut a scene into many frames.
    The scene can be any synthetic scene whose positions vary along
    two of its axes, such as those of
    :func:`~esis.data.synth.scene_sumer_observation`
    or :func:`~esis.data.synth.scene_iris`, and need not be observed by ESIS-I.

    Parameters
    ----------
    scene
        The scene to cut,
        whose inputs give the positions of the vertices of its cells.
        The grid of the positions need not be regular,
        but the further it is from a linear function of the indices of the
        vertices, the more cells each frame holds,
        since the cells near each rectangle are found from a linear fit.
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
        If the grid of the scene is so far from a linear function of the
        indices of its vertices that the cells near a rectangle are not found.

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

    if not isinstance(size, na.AbstractCartesian2dVectorArray):
        size = na.Cartesian2dVectorArray(size, size)
    angle = na.as_named_array(angle)
    mirror = na.as_named_array(mirror)

    inputs = scene.inputs
    outputs = scene.outputs
    position = inputs.position
    num_x = outputs.shape[axis_x]
    num_y = outputs.shape[axis_y]

    origin, step_x, step_y, residual = _affine(position, axis_x, axis_y)
    if center is None:
        center = origin + step_x * num_x / 2 + step_y * num_y / 2

    # the corners of each rectangle, carried back into the scene
    sign = na.ScalarArray(np.array([-1, 1]), axes="_corner_x")
    corner = na.Cartesian2dVectorArray(
        x=sign * size.x / 2,
        y=na.ScalarArray(np.array([-1, 1]), axes="_corner_y") * size.y / 2,
    )
    cos = np.cos(angle)
    sin = np.sin(angle)
    corner_x = cos * corner.x + sin * corner.y
    corner_y = -sin * corner.x + cos * corner.y
    corner = center + na.Cartesian2dVectorArray(
        x=np.where(mirror, -corner_x, corner_x),
        y=corner_y,
    )
    index_x, index_y = _index(corner, origin, step_x, step_y)

    # the cells around each rectangle, with room for how far the grid is
    # from the linear fit, the same number for every frame
    margin = int(np.ceil(na.as_named_array(residual).max().ndarray)) + 1
    axes_corner = ("_corner_x", "_corner_y")
    start_x = np.floor(index_x.min(axes_corner)).astype(int) - margin
    start_y = np.floor(index_y.min(axes_corner)).astype(int) - margin
    stop_x = np.ceil(index_x.max(axes_corner)).astype(int) + margin
    stop_y = np.ceil(index_y.max(axes_corner)).astype(int) + margin
    num_frame_x = int((stop_x - start_x).max().ndarray)
    num_frame_y = int((stop_y - start_y).max().ndarray)
    # a frame which needs fewer cells has the spare ones split between its
    # two sides
    start_x = start_x - (num_frame_x - (stop_x - start_x)) // 2
    start_y = start_y - (num_frame_y - (stop_y - start_y)) // 2

    # a mirrored frame takes the cells of the scene in reverse order,
    # so that its cells are not turned inside out
    cell_x = na.arange(0, num_frame_x, axis=axis_x)
    cell_y = na.arange(0, num_frame_y, axis=axis_y)
    vertex_x = na.arange(0, num_frame_x + 1, axis=axis_x)
    vertex_y = na.arange(0, num_frame_y + 1, axis=axis_y)
    index_cell_x = np.where(
        mirror, start_x + num_frame_x - 1 - cell_x, start_x + cell_x
    )
    index_cell_y = start_y + cell_y
    index_vertex_x = np.where(
        mirror, start_x + num_frame_x - vertex_x, start_x + vertex_x
    )
    index_vertex_y = start_y + vertex_y

    clipped_cell_x = np.clip(index_cell_x, 0, num_x - 1)
    clipped_cell_y = np.clip(index_cell_y, 0, num_y - 1)
    clipped_vertex_x = np.clip(index_vertex_x, 0, num_x)
    clipped_vertex_y = np.clip(index_vertex_y, 0, num_y)

    # the vertices beyond the edge of the scene continue its grid
    position = position[{axis_x: clipped_vertex_x, axis_y: clipped_vertex_y}]
    position = position + (index_vertex_x - clipped_vertex_x) * step_x
    position = position + (index_vertex_y - clipped_vertex_y) * step_y

    d = position - center
    dx = np.where(mirror, -d.x, d.x)
    position = na.Cartesian2dVectorArray(
        x=cos * dx - sin * d.y,
        y=sin * dx + cos * d.y,
    )

    unit = na.unit(outputs)
    nan = np.nan if unit is None else np.nan * unit
    zero = 0 if unit is None else 0 * unit
    observed = (index_cell_x == clipped_cell_x) & (index_cell_y == clipped_cell_y)
    values = outputs[{axis_x: clipped_cell_x, axis_y: clipped_cell_y}]
    values = np.where(observed, values, nan)

    middle = position.cell_centers(axes)
    inside = (np.abs(middle.x) <= size.x / 2) & (np.abs(middle.y) <= size.y / 2)
    values = np.where(inside, values, zero)

    # the other inputs which vary across the scene, such as the time of each
    # raster step, are taken from the nearest cell or vertex of the scene
    indices_cell = {axis_x: clipped_cell_x, axis_y: clipped_cell_y}
    indices_vertex = {axis_x: clipped_vertex_x, axis_y: clipped_vertex_y}
    components = dict(position=position)
    for name, component in inputs.components.items():
        if name == "position":
            continue
        shape = na.shape(component)
        index = dict()
        for axis, num in ((axis_x, num_x), (axis_y, num_y)):
            if shape.get(axis) == num:
                index[axis] = indices_cell[axis]
            elif shape.get(axis) == num + 1:
                index[axis] = indices_vertex[axis]
        if index:
            component = component[index]
        components[name] = component

    # the cells which are outside every rectangle are left out,
    # and the margin must be among them
    for axis in axes:
        lit = inside.any(tuple(a for a in inside.shape if a != axis))
        lit = lit.ndarray_aligned((axis,))
        if lit[0] or lit[~0]:
            raise ValueError(
                f"The grid of the scene is too far from regular "
                f"along {axis!r} for the cells near each frame to be found."
            )
        where = np.flatnonzero(lit)
        if where.size:
            start = int(where[0])
            stop = int(where[~0]) + 1
        else:
            start = stop = 0
        values = values[{axis: slice(start, stop)}]
        for name, component in components.items():
            num = na.shape(component).get(axis)
            if num == lit.size:
                components[name] = component[{axis: slice(start, stop)}]
            elif num == lit.size + 1:
                components[name] = component[{axis: slice(start, stop + 1)}]

    return na.FunctionArray(
        inputs=inputs.replace(**components),
        outputs=values,
    )
