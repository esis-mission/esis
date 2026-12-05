import pathlib
import numpy as np
import scipy.ndimage
import scipy.optimize
import astropy.units as u
import h5py
import named_arrays as na
import optika
import esis
from esis import _caching
from ... import _metrology

__all__ = [
    "aperture_measurement",
    "figure_measurement",
]

_packages = ("esis", "numpy", "scipy", "h5py")
"""
The packages which work out :func:`_figure_measurement` and
:func:`_aperture_measurement`.

This one is among them, since :mod:`joblib` keys the cache on the source of
each function but not on the source of the functions it calls, which a new
version of this package can change.
"""

_width_reference = 1 * u.mm
"""
The width of the Gaussian which smooths the reference before it is
subtracted from each map.

Smoothed this much, the reference keeps the structure which the maps share
with it, the errors of the interferometer, and loses most of the structure
which they do not: the noise of its measurement, the finish of the reference
sphere, and the rings of a speck of dust.
Smoothed by a quarter of a millimeter, the dust would leave a spot a few
nanometers deep in three of the maps, at the same place on the detector.
"""

_width_edge = 0.25 * u.mm
"""
The width of the border inside the clear aperture of each grating which is
left out of its map.

It is the rim where the ruled area of the grating meets the border of the
blank, which steps the phase of the light the interferometer measured.
"""

_period_cutoff = 0.75 * u.mm
"""
The period of the ripples whose amplitude the filter of each map halves.

Finer than this, the maps are mostly the error of the interferometer rather
than the figure of the gratings.
The three measurements of a grating are correlated there where they fell on
the same pixels of the camera of the interferometer, but not where they fell
on the same part of the grating, which moved a little between them.
At longer periods they are also correlated on the grating, but since it
moved so little, this does not tell the figure of the grating from the
errors of the interferometer.
"""

_angle_search = 8 * u.deg
"""
How far each grating is searched for turned about its axis, either way, in
the frame of the interferometer.
"""

_num_edge = 300
"""How many points along each edge of the clear aperture its fit samples."""

_sigma_fit = (3, 2, 1)
"""
The widths, in pixels, of the Gaussians which smooth each interferogram
before its edges are found, from the widest to the narrowest.

The clear aperture is found in the widest, and then fitted to each of the
others in turn.
"""

_iterations_max = 4000
"""The most iterations each fit of the clear aperture may take."""


def aperture_measurement(
    manufacturing_number: str | na.AbstractScalar,
    aperture: optika.apertures.AbstractPolygonalAperture,
    axis_vertex: str = "vertex",
) -> na.Cartesian2dVectorArray:
    """
    Load the clear aperture of each grating which flew, from its interferograms.

    The clear aperture of each grating is a trapezoid whose edges stand out in
    the interferograms saved with the maps of :func:`figure_measurement`, and
    the grating moved and turned a little between its three measurements.

    #.  ``aperture`` is fitted to the edges of the trapezoid in each
        interferogram, with the size of the pixels which the software of the
        interferometer saved with it.
    #.  The edges of the trapezoid are not quite where ``aperture`` puts
        them, since the coated area of a grating need not match the clear
        aperture of its drawing exactly.
        So each edge of ``aperture`` is then fitted on its own, as a straight
        line, to the three interferograms of the grating at once, since in
        any one of them the fit can catch on the fringes which ring along the
        inside of the edge.

    The clear aperture is where the fitted edges meet, in the coordinates in
    which ``aperture`` was fitted, those of the surface of the grating.
    ``aperture`` is symmetric about the :math:`x` axis, so the fit cannot tell
    which way the grating faced the interferometer about it, and the clear
    aperture is placed as the interferometer saw the grating, as the maps of
    :func:`figure_measurement` are.

    Parameters
    ----------
    manufacturing_number
        The number of the blank of each grating, such as ``"UBO-16-024"``,
        each of which must have been measured.
        The result has the axes of this array, as well as ``axis_vertex``.
    aperture
        The clear aperture of the gratings in their drawing, in the
        coordinates of their surfaces, which must be convex and the same for
        every grating.
    axis_vertex
        The name of the logical axis along the vertices, which are in the
        order of those of ``aperture``.

    Examples
    --------
    Plot the clear aperture of each grating over that of the drawing.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import numpy as np
        import astropy.units as u
        import named_arrays as na
        import esis

        numbers = na.ScalarArray(
            ndarray=np.array(["UBO-16-024", "UBO-16-017", "UBO-16-019", "UBO-16-014"]),
            axes="channel",
        )
        design = esis.flights.f1.optics.design(num_distribution=0)
        aperture = design.grating.surface.aperture
        vertices = esis.flights.f1.optics.gratings.figures.aperture_measurement(
            manufacturing_number=numbers,
            aperture=aperture,
        )
        drawing = aperture.transformation(aperture.vertices)

        fig, ax = plt.subplots(constrained_layout=True)
        ax.fill(
            drawing.y.ndarray.to_value(u.mm),
            drawing.x.ndarray.to_value(u.mm),
            fill=False,
            color="black",
            label="drawing",
        )
        for index, number in enumerate(numbers.ndarray):
            v = vertices[dict(channel=index)]
            ax.fill(
                v.y.ndarray.to_value(u.mm),
                v.x.ndarray.to_value(u.mm),
                fill=False,
                color=f"C{index}",
                label=number,
            )
        ax.set_aspect("equal")
        ax.set_xlabel("$y$ (mm)")
        ax.set_ylabel("$x$ (mm)")
        ax.legend()
    """
    corners = _corners_of(aperture)
    numbers = _numbers(manufacturing_number)
    outlines = [outline for outline, _ in _aperture_measurements(numbers, corners)]
    outlines = np.stack(outlines).reshape(numbers.ndarray.shape + (len(corners), 2))

    axes = numbers.axes + (axis_vertex,)
    return na.Cartesian2dVectorArray(
        x=na.ScalarArray(outlines[..., 0] * u.mm, axes=axes),
        y=na.ScalarArray(outlines[..., 1] * u.mm, axes=axes),
    )


def figure_measurement(
    manufacturing_number: str | na.AbstractScalar,
    aperture: optika.apertures.AbstractPolygonalAperture,
    axis_x: str = "grating_x",
    axis_y: str = "grating_y",
    period_cutoff: u.Quantity = _period_cutoff,
) -> na.FunctionArray[na.Cartesian2dVectorArray, na.ScalarArray]:
    """
    Load our measurement of the figure of the gratings which flew.

    We measured each of the four gratings three times at Montana State
    University in June 2018, with an interferometer at the center of
    curvature of the grating, while we measured its radius of curvature,
    and aligned it again before each measurement.
    The maps are downloaded from the
    `esis-data-2019 <https://github.com/esis-mission/esis-data-2019/releases/tag/metrology-v1.1>`_
    repository the first time they are needed, as the files which the
    software of the interferometer saved, and are made into the height of
    the surface of each grating as follows.

    #.  The interferometer measured the difference in the optical path to the
        grating and back.
        Its software subtracts a measurement of its reference sphere when it
        analyzes a map, but it saved the maps before that, so the reference
        is subtracted here, smoothed by a Gaussian :data:`_width_reference`
        wide.
        Half of the difference is the height of the surface.
    #.  The grating moved and turned a little between its measurements.
        It is found in the interferogram saved with each map, as
        :func:`aperture_measurement` describes, and the map is interpolated
        onto a grid in the coordinates of the grating, spaced like the pixels
        of the first of the three maps.
    #.  The map is cut to the clear aperture which
        :func:`aperture_measurement` finds, less a border :data:`_width_edge`
        wide, where the ruled area of the grating meets the border of its
        blank.
    #.  Piston, tilt, and power are removed from each map, since they are
        how the grating was aligned rather than its figure.
        Its radius of curvature was measured on its own.
    #.  The three maps of each grating are averaged where all three of them
        measured it.
    #.  The structure finer than ``period_cutoff`` is filtered out of the
        mean, since it is mostly the error of the interferometer, by
        convolving it with a Gaussian which halves the amplitude of a ripple
        of that period, and piston, tilt, and power are removed from the
        result.

    The clear aperture is symmetric about the :math:`x` axis, so the fit
    cannot tell which way the grating faced the interferometer about it.
    The map is placed as the interferometer saw the grating, with the rows
    of its pixels along :math:`x` and its columns along :math:`y`.

    Parameters
    ----------
    manufacturing_number
        The number of the blank of each grating, such as ``"UBO-16-024"``,
        each of which must have been measured.
        The result has the axes of this array, as well as ``axis_x`` and
        ``axis_y``.
    aperture
        The clear aperture of the gratings in their drawing, in the
        coordinates of their surfaces, which must be convex and the same for
        every grating.
    axis_x
        The name of the logical axis along :math:`x`, from the inner edge of
        the clear aperture to its outer edge.
    axis_y
        The name of the logical axis along :math:`y`.
    period_cutoff
        The period of the ripples whose amplitude the filter halves.
        The default is :data:`_period_cutoff`, and zero leaves the mean of the
        maps unfiltered.

    Examples
    --------
    Plot the map of each grating.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import esis

        grating = esis.flights.f1.optics.as_built_unfocused().grating
        design = esis.flights.f1.optics.design(num_distribution=0).grating
        figure = esis.flights.f1.optics.gratings.figures.figure_measurement(
            manufacturing_number=grating.manufacturing_number,
            aperture=design.surface.aperture,
        )

        fig, axs = na.plt.subplots(
            axis_cols="channel",
            ncols=figure.outputs.shape["channel"],
            sharex=True,
            sharey=True,
            constrained_layout=True,
            figsize=(10, 3),
        )
        na.plt.pcolormesh(
            figure.inputs.y.to(u.mm).value,
            figure.inputs.x.to(u.mm).value,
            C=figure.outputs.to(u.nm).value,
            ax=axs,
            cmap="RdBu_r",
            vmin=-8,
            vmax=8,
        )
        for ax in axs.ndarray:
            ax.set_aspect("equal")
            ax.set_xlabel("$y$ (mm)")
        axs.ndarray[0].set_ylabel("$x$ (mm)")
    """
    corners = _corners_of(aperture)
    numbers = _numbers(manufacturing_number)
    apertures = _aperture_measurements(numbers, corners)
    height = []
    for number, (outline, params) in zip(numbers.ndarray.flat, apertures):
        x, y, height_number = _figure_measurement(
            number=str(number),
            corners=corners,
            outline=outline,
            params=params,
            width_reference=_width_reference.to_value(u.mm),
            width_edge=_width_edge.to_value(u.mm),
            period_cutoff=period_cutoff.to_value(u.mm),
            known_hash=_metrology._hash,
            versions=_caching.versions(*_packages),
        )
        height.append(height_number)
    height = np.stack(height)

    return na.FunctionArray(
        inputs=na.Cartesian2dVectorArray(
            x=na.ScalarArray(x * u.mm, axes=axis_x),
            y=na.ScalarArray(y * u.mm, axes=axis_y),
        ),
        outputs=na.ScalarArray(
            ndarray=height.reshape(numbers.ndarray.shape + height.shape[1:]) * u.nm,
            axes=numbers.axes + (axis_x, axis_y),
        ),
    )


def _corners_of(
    aperture: optika.apertures.AbstractPolygonalAperture,
) -> tuple[tuple[float, float], ...]:
    """
    Return the corners of a clear aperture, in millimeters, in order around it.

    Parameters
    ----------
    aperture
        The clear aperture of the gratings, the same for every grating.

    Raises
    ------
    ValueError
        If the clear aperture differs from one grating to another.
    """
    vertices = aperture.vertices
    if aperture.transformation is not None:
        vertices = aperture.transformation(vertices)
    vertices = vertices.broadcast_to(vertices.shape)
    if tuple(vertices.shape) != ("vertex",):
        raise ValueError(
            "the clear aperture must be that of the drawing, the same for every "
            "grating, such as that of esis.flights.f1.optics.design().grating, "
            f"but its vertices have the shape {vertices.shape}."
        )
    return tuple(
        (float(x), float(y))
        for x, y in zip(
            vertices.x.ndarray.to_value(u.mm),
            vertices.y.ndarray.to_value(u.mm),
        )
    )


def _numbers(manufacturing_number: str | na.AbstractScalar) -> na.ScalarArray:
    """
    Return the numbers of the blanks of the gratings as an array of strings.

    Parameters
    ----------
    manufacturing_number
        The number of the blank of each grating, or of one grating.
    """
    numbers = na.as_named_array(manufacturing_number)
    return na.ScalarArray(np.asarray(numbers.ndarray), axes=numbers.axes)


def _aperture_measurements(
    numbers: na.ScalarArray,
    corners: tuple[tuple[float, float], ...],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Find the clear aperture of each grating, in the order of ``numbers.ndarray.flat``.

    Parameters
    ----------
    numbers
        The number of the blank of each grating.
    corners
        The corners of the clear aperture of the drawing, in millimeters, in
        order around it.
    """
    return [
        _aperture_measurement(
            number=str(number),
            corners=corners,
            known_hash=_metrology._hash,
            versions=_caching.versions(*_packages),
        )
        for number in numbers.ndarray.flat
    ]


def _paths(number: str) -> list[pathlib.Path]:
    """
    Return the files of the measurements of a grating.

    Parameters
    ----------
    number
        The number of the blank of the grating.

    Raises
    ------
    ValueError
        If there is no measurement of the grating.
    """
    directory = _metrology._path_directory() / "gratings"
    blank = number.split("-")[-1]
    paths = sorted(directory.glob(f"EUV_{blank}_Confocal_*.h5"))
    if not paths:
        raise ValueError(f"there is no measurement of the grating {number}.")
    return paths


@esis.memory.cache
def _aperture_measurement(
    number: str,
    corners: tuple[tuple[float, float], ...],
    known_hash: str,
    versions: dict[str, None | str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the clear aperture of one grating, and remember it.

    ``known_hash`` and ``versions`` are not read here. They are arguments so
    that they are part of the key the cache is looked up by, so that a new
    release of the measurements, or of any of :data:`_packages`, finds the
    clear aperture again rather than returning the old one.

    Parameters
    ----------
    number
        The number of the blank of the grating.
    corners
        The corners of the clear aperture of the drawing, in millimeters, in
        order around it.
    known_hash
        The hash of the archive of the measurements.
    versions
        The versions of :data:`_packages`.

    Returns
    -------
    outline
        The corners of the clear aperture which the interferograms show, in
        millimeters, in the order of ``corners``.
    params
        The column and the row of the origin of the grating, and the angle,
        in radians, by which it is turned, in each interferogram, in the
        order of :func:`_paths`.
    """
    corners = np.array(corners)
    interferograms = []
    for path in _paths(number):
        intensity, spacing = _interferogram(path)
        params = _register(intensity, corners, spacing)
        interferograms.append((intensity, spacing, params))
    outline = _fit_outline(interferograms, corners)
    return outline, np.stack([params for _, _, params in interferograms])


@esis.memory.cache
def _figure_measurement(
    number: str,
    corners: tuple[tuple[float, float], ...],
    outline: np.ndarray,
    params: np.ndarray,
    width_reference: float,
    width_edge: float,
    period_cutoff: float,
    known_hash: str,
    versions: dict[str, None | str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute :func:`figure_measurement` for one grating, and remember it.

    ``known_hash`` and ``versions`` are not read here. They are arguments so
    that they are part of the key the cache is looked up by, so that a new
    release of the measurements, or of any of :data:`_packages`, works out
    the maps again rather than returning the old ones.
    ``outline`` and ``params`` are arguments rather than found here for the
    same reason, so that the maps are worked out again whenever the clear
    aperture is.

    Parameters
    ----------
    number
        The number of the blank of the grating.
    corners
        The corners of the clear aperture of the drawing, in millimeters, in
        order around it, which the grid covers.
    outline
        The clear aperture of the grating which its interferograms show, the
        ``outline`` of :func:`_aperture_measurement`.
    params
        Where the grating is in each of its interferograms, the ``params`` of
        :func:`_aperture_measurement`.
    width_reference
        :data:`_width_reference`, in millimeters.
    width_edge
        :data:`_width_edge`, in millimeters.
    period_cutoff
        The period of the ripples whose amplitude the filter of the mean
        halves, in millimeters.
    known_hash
        The hash of the archive of the measurements.
    versions
        The versions of :data:`_packages`.

    Returns
    -------
    x
        The :math:`x` coordinate of each row of the grid, in millimeters.
    y
        The :math:`y` coordinate of each column of the grid, in millimeters.
    height
        The height of the surface of the grating, in nanometers, along
        :math:`x` and :math:`y`.
    """
    paths = _paths(number)
    corners = np.array(corners)

    with h5py.File(paths[0], "r") as file:
        xpix = file["measurement0/genraw"].attrs["xpix"]
    spacing = u.Quantity(_text(xpix)).to_value(u.mm)
    x = _axis(corners[:, 0], spacing)
    y = _axis(corners[:, 1], spacing)
    x_grid, y_grid = np.meshgrid(x, y, indexing="ij")

    inside = _distance(outline, x_grid, y_grid) <= -width_edge

    maps = []
    for path, params_path in zip(paths, params):
        height, spacing_path = _height(path, width_reference)
        column, row = _pixel(params_path, spacing_path, x_grid, y_grid)
        sampled = scipy.ndimage.map_coordinates(
            input=height,
            coordinates=[row, column],
            order=1,
            mode="constant",
            cval=np.nan,
        )
        sampled[~inside] = np.nan
        maps.append(_remove(sampled, x_grid, y_grid))

    maps = np.stack(maps)
    measured = np.all(np.isfinite(maps), axis=0)
    mean = np.where(measured, np.mean(maps, axis=0), np.nan)
    mean = _metrology._smooth(mean, period_cutoff, spacing)
    return x, y, _remove(mean, x_grid, y_grid)


def _text(value: bytes | str | float | np.generic) -> str:
    """Return an attribute saved by 4Sight as text."""
    if isinstance(value, bytes):
        value = value.decode()
    return str(value).strip()


def _height(
    path: pathlib.Path,
    width_reference: float,
) -> tuple[np.ndarray, float]:
    """
    Read one map, and make it into the height of the surface.

    Parameters
    ----------
    path
        The file saved by 4Sight.
    width_reference
        :data:`_width_reference`, in millimeters.

    Returns
    -------
    height
        The height of the surface on each pixel, in nanometers, NaN where it
        was masked.
    spacing
        The size of the pixels, in millimeters.

    Raises
    ------
    ValueError
        If any pixel of the reference was masked.
    """
    with h5py.File(path, "r") as file:
        measurement = file["measurement0"]
        group = measurement["genraw"]
        group_reference = measurement["analyzed/opts/refdata"]
        data = group["data"][...].astype(float)
        reference = group_reference["data"][...].astype(float)
        wavelength = u.Quantity(_text(group.attrs["wavelength"]))
        wavelength_reference = u.Quantity(_text(group_reference.attrs["wavelength"]))
        wedge = float(_text(group.attrs["wedge"]))
        wedge_reference = float(_text(group_reference.attrs["wedge"]))
        spacing = u.Quantity(_text(group.attrs["xpix"])).to_value(u.mm)

    # Masked pixels hold the largest 32-bit number. The data are in waves,
    # multiplied by the wedge, so dividing by it gives the difference in the
    # optical path which the interferometer measured.
    masked = np.finfo(np.float32).max
    data = np.where(data == masked, np.nan, data)
    if np.any(reference == masked):
        raise ValueError(f"the reference saved in {path.name} is masked.")
    path_difference = data / wedge * wavelength.to_value(u.nm)
    path_reference = reference / wedge_reference * wavelength_reference.to_value(u.nm)

    path_reference = scipy.ndimage.gaussian_filter(
        input=path_reference,
        sigma=width_reference / spacing,
    )

    # The light crossed the gap above the surface twice.
    height = (path_difference - path_reference) / 2

    return height, spacing


def _interferogram(path: pathlib.Path) -> tuple[np.ndarray, float]:
    """
    Read the interferogram saved with one map.

    Parameters
    ----------
    path
        The file saved by 4Sight.

    Returns
    -------
    intensity
        The interferogram.
    spacing
        The size of the pixels, in millimeters.
    """
    with h5py.File(path, "r") as file:
        measurement = file["measurement0"]
        intensity = measurement["reserve_interferogram/frame1/data"][...]
        xpix = measurement["genraw"].attrs["xpix"]
    return intensity, u.Quantity(_text(xpix)).to_value(u.mm)


def _axis(
    coordinate: np.ndarray,
    spacing: float,
) -> np.ndarray:
    """
    Return the coordinates of a grid which covers the corners.

    The grid is on the multiples of its spacing.

    Parameters
    ----------
    coordinate
        One coordinate of each corner of the clear aperture.
    spacing
        The spacing of the grid.
    """
    start = np.floor(coordinate.min() / spacing)
    stop = np.ceil(coordinate.max() / spacing)
    return np.arange(start, stop + 1) * spacing


def _distance(
    corners: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    How far each position is outside a convex polygon, negative inside it.

    It is exact within the polygon, and near its edges outside it.

    Parameters
    ----------
    corners
        The corners of the polygon, in order around it.
    x
        The :math:`x` coordinate of each position.
    y
        The :math:`y` coordinate of each position.
    """
    center = corners.mean(axis=0)
    result = np.full(np.shape(x), -np.inf)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        normal = _normal(a, b, center)
        result = np.maximum(result, (x - a[0]) * normal[0] + (y - a[1]) * normal[1])
    return result


def _normal(
    a: np.ndarray,
    b: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    """
    Return the unit normal of an edge of a convex polygon, pointing out of it.

    Parameters
    ----------
    a
        The corner at which the edge starts.
    b
        The corner at which the edge ends.
    center
        A point inside the polygon.
    """
    tangent = (b - a) / np.linalg.norm(b - a)
    normal = np.array([tangent[1], -tangent[0]])
    if np.dot(center - a, normal) > 0:
        normal = -normal
    return normal


def _edge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Points spread along an edge, short of its ends.

    The ends are left out because there the edges of the trapezoid in the
    interferogram are rounded off.

    Parameters
    ----------
    a
        The corner at which the edge starts.
    b
        The corner at which the edge ends.
    """
    t = (np.arange(_num_edge)[:, np.newaxis] + 0.5) / _num_edge
    t = 0.05 + 0.9 * t
    return a + t * (b - a)


def _edges(corners: np.ndarray) -> np.ndarray:
    """
    Points spread along each edge of a polygon, short of its corners.

    Parameters
    ----------
    corners
        The corners of the polygon, in order around it.
    """
    pairs = zip(corners, np.roll(corners, -1, axis=0))
    return np.concatenate([_edge(a, b) for a, b in pairs])


def _pixel(
    params: np.ndarray,
    spacing: float,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the column and the row of the pixel at each position on the grating.

    Parameters
    ----------
    params
        The column and the row of the origin of the grating, and the angle,
        in radians, by which the grating is turned in the interferogram.
    spacing
        The size of the pixels.
    x
        The :math:`x` coordinate of each position, along the rows.
    y
        The :math:`y` coordinate of each position, along the columns.
    """
    column, row, angle = params
    cos, sin = np.cos(angle), np.sin(angle)
    return (
        column + (sin * x + cos * y) / spacing,
        row + (cos * x - sin * y) / spacing,
    )


def _gradient(intensity: np.ndarray, sigma: float) -> np.ndarray:
    """
    Return the magnitude of the gradient of the smoothed interferogram.

    The edges of the clear aperture are where it is largest, whichever side
    of them is brighter.

    Parameters
    ----------
    intensity
        The interferogram.
    sigma
        The width of the Gaussian which smooths it, in pixels.
    """
    result = scipy.ndimage.gaussian_gradient_magnitude(
        input=intensity.astype(float),
        sigma=sigma,
    )
    return result / result.mean()


def _coefficients(intensity: np.ndarray, sigma: float) -> np.ndarray:
    """
    Return the cubic spline coefficients of :func:`_gradient`.

    The edges are interpolated with cubic splines, since linear interpolation
    peaks only on the pixels themselves, which pulls an edge along a row or a
    column of the pixels onto one of them.

    Parameters
    ----------
    intensity
        The interferogram.
    sigma
        The width of the Gaussian which smooths it, in pixels.
    """
    return scipy.ndimage.spline_filter(
        input=_gradient(intensity, sigma),
        order=3,
        mode="nearest",
    )


def _mean_edge(
    coefficients: np.ndarray,
    params: np.ndarray,
    spacing: float,
    points: np.ndarray,
) -> float:
    """
    Return the mean of the edges of an interferogram at points on the grating.

    Parameters
    ----------
    coefficients
        The output of :func:`_coefficients`.
    params
        The column and the row of the origin of the grating, and the angle,
        in radians, by which the grating is turned in the interferogram.
    spacing
        The size of the pixels.
    points
        The :math:`x` and :math:`y` coordinates of each point, along the last
        axis.
    """
    column, row = _pixel(params, spacing, points[:, 0], points[:, 1])
    edge = scipy.ndimage.map_coordinates(
        input=coefficients,
        coordinates=[row, column],
        order=3,
        mode="nearest",
        prefilter=False,
    )
    return edge.mean()


def _register(
    intensity: np.ndarray,
    corners: np.ndarray,
    spacing: float,
) -> np.ndarray:
    """
    Find the clear aperture in an interferogram.

    The outline of the clear aperture is first correlated with the edges of
    the interferogram at each whole degree within :data:`_angle_search`, and
    the best match is then refined by maximizing the mean of the edges along
    the outline, on the interferogram smoothed less and less.

    Parameters
    ----------
    intensity
        The interferogram.
    corners
        The corners of the clear aperture, in order around it.
    spacing
        The size of the pixels.

    Returns
    -------
    The column and the row of the origin of the grating, and the angle, in
    radians, by which the grating is turned.

    Raises
    ------
    RuntimeError
        If the fit does not converge.
    """
    points = _edges(corners)

    gradient = _gradient(intensity, _sigma_fit[0])
    spectrum = np.fft.rfft2(gradient)
    limit = _angle_search.to_value(u.deg)
    best = -np.inf
    params = np.zeros(3)
    for angle in np.deg2rad(np.arange(-limit, limit + 0.5, 1)):
        column, row = _pixel((0, 0, angle), spacing, points[:, 0], points[:, 1])
        outline = np.zeros_like(gradient)
        index = (
            np.round(row).astype(int) % gradient.shape[0],
            np.round(column).astype(int) % gradient.shape[1],
        )
        np.add.at(outline, index, 1)
        correlation = np.fft.irfft2(
            spectrum * np.conj(np.fft.rfft2(outline)),
            s=gradient.shape,
        )
        index_max = np.unravel_index(np.argmax(correlation), correlation.shape)
        if correlation[index_max] > best:
            best = correlation[index_max]
            params = np.array([index_max[1], index_max[0], angle], dtype=float)

    for sigma in _sigma_fit:
        coefficients = _coefficients(intensity, sigma)

        def merit(p: np.ndarray, coefficients: np.ndarray = coefficients) -> float:
            return -_mean_edge(coefficients, p, spacing, points)

        step = np.array([2, 2, np.deg2rad(0.5)])
        fit = scipy.optimize.minimize(
            fun=merit,
            x0=params,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([params, params + np.diag(step)]),
                "xatol": 1e-4,
                "fatol": 1e-9,
                "maxiter": _iterations_max,
            },
        )
        if not fit.success:
            raise RuntimeError(f"the clear aperture was not found: {fit.message}")
        params = fit.x

    return params


def _moved(
    a: np.ndarray,
    b: np.ndarray,
    normal: np.ndarray,
    shift: float,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Move an edge along its normal, and turn it about its middle.

    Parameters
    ----------
    a
        The corner at which the edge starts.
    b
        The corner at which the edge ends.
    normal
        The unit normal of the edge.
    shift
        How far the edge is moved along ``normal``.
    angle
        The angle, in radians, by which the edge is turned toward ``normal``.

    Returns
    -------
    The ends of the moved edge.
    """
    middle = (a + b) / 2 + shift * normal
    along = np.cos(angle) * (b - a) + np.sin(angle) * np.linalg.norm(b - a) * normal
    return middle - along / 2, middle + along / 2


def _fit_outline(
    interferograms: list[tuple[np.ndarray, float, np.ndarray]],
    corners: np.ndarray,
) -> np.ndarray:
    """
    Fit each edge of the clear aperture to several interferograms at once.

    Each edge is moved along its normal and turned about its middle, as a
    straight line, to maximize the mean of the edges of the interferograms
    along it, on the interferograms smoothed less and less.
    In any one interferogram, the fit can catch on the fringes which ring
    along the inside of the edge, but they fall differently in each.

    Parameters
    ----------
    interferograms
        Each interferogram, the size of its pixels, and the column and the
        row of the origin of the grating and the angle by which it is turned
        in the interferogram, as :func:`_register` found them.
    corners
        The corners of the clear aperture, in order around it.

    Returns
    -------
    The corners where the fitted edges meet, in the same order.

    Raises
    ------
    RuntimeError
        If the fit does not converge.
    """
    center = corners.mean(axis=0)
    edges = [
        (a, b, _normal(a, b, center))
        for a, b in zip(corners, np.roll(corners, -1, axis=0))
    ]
    lines = np.zeros((len(edges), 2))

    for sigma in _sigma_fit:
        coefficients = [_coefficients(i, sigma) for i, _, _ in interferograms]
        for index, (a, b, normal) in enumerate(edges):

            def merit(
                p: np.ndarray,
                a: np.ndarray = a,
                b: np.ndarray = b,
                normal: np.ndarray = normal,
                coefficients: list[np.ndarray] = coefficients,
            ) -> float:
                points = _edge(*_moved(a, b, normal, p[0], p[1]))
                edge = [
                    _mean_edge(c, params, spacing, points)
                    for c, (_, spacing, params) in zip(coefficients, interferograms)
                ]
                return -np.mean(edge)

            # Two pixels, and half a degree.
            step = np.array([2 * interferograms[0][1], np.deg2rad(0.5)])
            x0 = lines[index]
            fit = scipy.optimize.minimize(
                fun=merit,
                x0=x0,
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack([x0, x0 + np.diag(step)]),
                    "xatol": 1e-4,
                    "fatol": 1e-9,
                    "maxiter": _iterations_max,
                },
            )
            if not fit.success:
                raise RuntimeError(
                    f"the edges of the clear aperture were not found: {fit.message}"
                )
            lines[index] = fit.x

    moved = [_moved(a, b, normal, *p) for (a, b, normal), p in zip(edges, lines)]
    result = []
    for (a1, b1), (a2, b2) in zip(moved[-1:] + moved[:-1], moved):
        s, _ = np.linalg.solve(np.stack([b1 - a1, a2 - b2], axis=-1), a2 - a1)
        result.append(a1 + s * (b1 - a1))
    return np.array(result)


def _remove(
    height: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """
    Remove piston, tilt, and power from a map, fitted where it was measured.

    Parameters
    ----------
    height
        The map, NaN where it was not measured.
    x
        The :math:`x` coordinate of each pixel.
    y
        The :math:`y` coordinate of each pixel.
    """
    measured = np.isfinite(height)
    basis = np.stack([np.ones_like(x), x, y, x**2 + y**2], axis=-1)
    coefficients, *_ = np.linalg.lstsq(basis[measured], height[measured], rcond=None)
    return height - basis @ coefficients
