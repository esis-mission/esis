import math
import numpy as np
import astropy.units as u
import astropy.constants
import named_arrays as na
import optika
import ctis
import esis
from ...spectrum import O_V

__all__ = [
    "coordinates_level_4",
    "instrument_level_4",
]

_tolerance = 1e-9
"""
How far a ratio of an extent to a pitch may be above a whole number and still
be taken as that number of cells, so that rounding does not add a cell.
"""


def coordinates_level_4(
    field: u.Quantity | na.AbstractCartesian2dVectorArray,
    velocity_max: u.Quantity = 210 * u.km / u.s,
    pitch_field: u.Quantity = 0.75 * u.arcsec,
    pitch_velocity: u.Quantity = 17.5 * u.km / u.s,
    wavelength_rest: None | u.Quantity | na.AbstractScalar = None,
    axis_velocity: str = "velocity",
    axis_field_x: str = "field_x",
    axis_field_y: str = "field_y",
) -> na.DopplerPositionalVectorArray:
    r"""
    Return the grid which the images of ESIS-I are inverted onto.

    Every inversion of the images into a Level-4 cube of
    :math:`\text{O\,V}\;630\,\AA`, whether by MART or by a neural network,
    uses this grid, so that their results can be compared cell for cell,
    and a network is trained on the grid it is later used on.

    The grid is the vertices of square cells in the field of view,
    centered on the axis of the instrument,
    and of bins of Doppler velocity, centered on the rest wavelength.
    Its defaults are those of the production grid of ESIS-I:
    cells of 0.75 arcseconds and bins of 17.5 kilometers per second,
    24 bins from :math:`-210` to :math:`+210` kilometers per second,
    about the size of a pixel of the sensors in each direction,
    as the plate scale and the dispersion of
    :func:`~esis.flights.f1.optics.design` show.

    Parameters
    ----------
    field
        The width and height of the grid,
        which is widened to a whole number of cells.
        If a scalar, the grid is square.
        Each must be positive.
    velocity_max
        The largest speed the grid holds, toward or away from the observer,
        which is widened to a whole number of bins.
        It must be positive.
    pitch_field
        The width of each cell in the field of view.
    pitch_velocity
        The width of each bin of Doppler velocity.
    wavelength_rest
        The rest wavelength of the line which the velocities are measured from.
        If :obj:`None`, that of :math:`\text{O\,V}\;630\,\AA`.
        An array of rest wavelengths gives a grid for each line,
        along its axes.
    axis_velocity
        The logical axis corresponding to changes in Doppler velocity.
    axis_field_x
        The logical axis corresponding to changes in the :math:`x` coordinate
        of the field.
    axis_field_y
        The logical axis corresponding to changes in the :math:`y` coordinate
        of the field.

    Raises
    ------
    ValueError
        If the width, the height, or the largest speed is not a positive
        scalar.

    Examples
    --------
    Make the grid of a frame of the training set, 86 arcseconds across,
    and compare its cells and bins with the plate scale and the dispersion
    of the design at O V.

    .. jupyter-execute::

        import astropy.units as u
        import esis

        coordinates = esis.flights.f1.data.coordinates_level_4(
            field=86 * u.arcsec,
        )

        instrument = esis.flights.f1.optics.design_single(num_distribution=0)
        wavelength = esis.flights.f1.spectrum.O_V.wavelength

        print(coordinates.shape)
        print(instrument.system.plate_scale(wavelength).to(u.arcsec / u.pix))
        print(instrument.dispersion_doppler(wavelength))
    """
    if wavelength_rest is None:
        wavelength_rest = O_V.wavelength
    if not isinstance(field, na.AbstractCartesian2dVectorArray):
        field = na.Cartesian2dVectorArray(field, field)

    # the number of bins of velocity and of cells along x and y
    extents = {
        "`velocity_max`": (velocity_max, 2 * velocity_max / pitch_velocity),
        "The width of `field`": (field.x, field.x / pitch_field),
        "The height of `field`": (field.y, field.y / pitch_field),
    }
    num = []
    for name, (extent, ratio) in extents.items():
        ratio = na.as_named_array(ratio)
        if ratio.shape:
            raise ValueError(
                f"{name} must be a scalar, but it has the shape {ratio.shape}."
            )
        ratio = u.Quantity(ratio.ndarray).to_value(u.dimensionless_unscaled)
        if not ratio > 0:
            raise ValueError(f"{name} must be positive, but it is {extent}.")
        num.append(math.ceil(ratio - _tolerance))
    num_velocity, num_x, num_y = num

    limit_velocity = num_velocity * pitch_velocity / 2
    velocity = na.linspace(
        start=-limit_velocity,
        stop=limit_velocity,
        axis=axis_velocity,
        num=num_velocity + 1,
    )

    half = na.Cartesian2dVectorArray(num_x, num_y) * pitch_field / 2
    position = na.Cartesian2dVectorLinearSpace(
        start=-half,
        stop=half,
        axis=na.Cartesian2dVectorArray(axis_field_x, axis_field_y),
        num=na.Cartesian2dVectorArray(num_x + 1, num_y + 1),
    )

    return na.DopplerPositionalVectorArray.from_velocity(
        velocity=velocity,
        wavelength_rest=wavelength_rest,
        position=position,
    )


def _ions(
    lines: na.FunctionArray[na.CartesianNdVectorArray, na.AbstractScalar],
    axis_ion: str,
) -> na.ScalarArray:
    """
    Name the ions which emit the given spectral lines.

    Each ion is named once, in the order of its first line.

    Parameters
    ----------
    lines
        The spectral lines, in the layout of
        :func:`~esis.flights.f1.spectrum.lines`.
    axis_ion
        The logical axis of the result, which separates the ions.
    """
    ion = lines.inputs.components["ion"]
    names = list(dict.fromkeys(ion.ndarray.tolist()))
    return na.ScalarArray(np.array(names), axes=axis_ion)


def _wavelength_linearized(
    wavelength: na.AbstractScalar,
    velocity: na.AbstractScalar,
    axis_line: str,
) -> na.ScalarArray:
    """
    Choose the wavelengths which the optics are linearized at.

    They are those of each spectral line at rest and at the two ends of the
    grid of velocities, so that they span every wavelength which the model
    images, along one axis and in increasing order, which the model of the
    effective area of the linear system interpolates along.
    There are three for each line, as many as the quadratic which the
    linear system fits in wavelength needs, however few the lines are.

    Parameters
    ----------
    wavelength
        The rest wavelength of each spectral line, along `axis_line`.
    velocity
        The velocities of the grid of each scene.
    axis_line
        The logical axis of `wavelength`, which separates the spectral lines.
    """
    axis_shift = f"{axis_line}_shift"
    axis_linearized = f"{axis_line}_linearized"

    shift = na.linspace(velocity.min(), velocity.max(), axis=axis_shift, num=3)
    shift = (shift / astropy.constants.c).to(u.dimensionless_unscaled)

    result = wavelength * (1 + shift)
    result = result.combine_axes((axis_line, axis_shift), axis_new=axis_linearized)

    return result[np.argsort(result, axis=axis_linearized)]


def instrument_level_4(
    lines: na.FunctionArray[na.CartesianNdVectorArray, na.AbstractScalar],
    field: u.Quantity | na.AbstractCartesian2dVectorArray,
    velocity_max: u.Quantity = 210 * u.km / u.s,
    pitch_field: u.Quantity = 0.75 * u.arcsec,
    pitch_velocity: u.Quantity = 17.5 * u.km / u.s,
    system: None | optika.systems.AbstractLinearSystem = None,
    channel: None | na.AbstractScalar = None,
    where_sensor: None | na.AbstractScalarArray = None,
    axis_channel: str = "channel",
    axis_ion: str = "ion",
    axis_line: str = "line",
    axis_velocity: str = "velocity",
    axis_field_x: str = "field_x",
    axis_field_y: str = "field_y",
) -> ctis.instruments.OptikaInstrument:
    r"""
    Return the model of ESIS-I which its images are inverted on.

    The passband of ESIS-I holds several spectral lines,
    and all of them land on the same sensors,
    so an inversion has to account for each of them to recover any one.
    This model gives every ion of `lines` a scene of its own,
    on the grid of :func:`coordinates_level_4`,
    and images each of its lines from that one scene:
    at the wavelengths of the line,
    and as bright as the line is next to the brightest line of the ion.
    The lines of an ion are tied together in this way,
    which leaves an inversion one scene to find for each ion,
    not one for each line.

    Tying the lines is what separates
    :math:`\text{Mg\,X}\;609.8\,\AA` from
    :math:`\text{O\,IV}\;609.8\,\AA`,
    which land within about a pixel of one another:
    the other line of each ion,
    :math:`\text{Mg\,X}\;624.9\,\AA` and
    :math:`\text{O\,IV}\;608.4\,\AA`,
    is clear of the blend, and it fixes the scene of its ion.

    The scene of an ion is in units of the photons of its brightest line,
    and its velocities are measured from the rest wavelength of that line.
    The ions are in the order of their first line in `lines`,
    and the model names them, as its
    :attr:`~ctis.instruments.OptikaInstrument.ion`,
    so the scene of an ion is found by its name.

    Parameters
    ----------
    lines
        The spectral lines which the model images,
        in the layout of :func:`~esis.flights.f1.spectrum.lines`:
        along `axis_line`, the rest wavelength of each line and the name of
        its ion as the components ``wavelength`` and ``ion`` of the inputs,
        and the photons it emits for each photon of the brightest line of
        its ion as the outputs.
    field
        The width and height of the grid of each scene,
        as :func:`coordinates_level_4` takes it.
    velocity_max
        The largest speed which the grid of each scene holds,
        toward or away from the observer.
    pitch_field
        The width of each cell in the field of view.
    pitch_velocity
        The width of each bin of Doppler velocity.
    system
        The linear model of the optics, with its channels along
        `axis_channel`.
        If :obj:`None` (the default), the distortion fit of the flight,
        :func:`~esis.flights.f1.optics.distortion_fit`,
        linearized at the wavelengths of each of `lines` at rest and at the
        two ends of the grid of velocities, so that the lines can be given
        in any order, and one line is enough.
    channel
        The name of each channel of `system`, along `axis_channel`.
        If :obj:`None` (the default), the names of the cameras of the
        flight, which are those of the default `system`.
    where_sensor
        The pixels of the sensors which the model accounts for,
        as an array of booleans which is true for each of them,
        or :obj:`None` (the default) for every pixel.
        The pixels which the mask of the storage region shades are not
        accounted for, so this is usually the opposite of
        :meth:`~esis.data.Level_1.where_shadow`.
    axis_channel
        The logical axis corresponding to changing camera channel.
    axis_ion
        The logical axis of the scene which separates the ions.
    axis_line
        The logical axis of `lines`, which separates the spectral lines.
    axis_velocity
        The logical axis corresponding to changes in Doppler velocity.
    axis_field_x
        The logical axis corresponding to changes in the :math:`x` coordinate
        of the field.
    axis_field_y
        The logical axis corresponding to changes in the :math:`y` coordinate
        of the field.

    Raises
    ------
    ValueError
        If `lines` has any axis other than `axis_line`.

    Examples
    --------
    Model the lines which CHIANTI computes for this flight on a grid 120
    arcseconds across, and image a scene in which every ion is as bright as
    the others at every velocity.
    Each line makes its own image of the grid,
    displaced along the dispersion by its wavelength,
    and the images of neighboring lines overlap.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import named_arrays as na
        import esis

        lines = esis.flights.f1.spectrum.lines()

        instrument = esis.flights.f1.data.instrument_level_4(
            lines=lines,
            field=120 * u.arcsec,
        )

        # a scene which is as bright in every cell of the grid of every ion
        axes = ("velocity", "field_x", "field_y")
        shape = instrument.coordinates_scene.cell_centers(axes).shape
        unit = u.photon / u.s / u.cm**2 / u.arcsec**2 / u.AA
        scene = na.ScalarArray.ones(shape) * unit

        image = instrument.image(scene, noise=False)

        index = dict(channel=0)
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        ax.imshow(
            image.outputs[index].ndarray_aligned(("detector_y", "detector_x")).value,
            origin="lower",
            interpolation="none",
        )
        ax.set_title(f"channel {instrument.channel[index].ndarray}")
        ax.set_xlabel("detector $x$ (pix)")
        ax.set_ylabel("detector $y$ (pix)");
    """
    shape_lines = lines.shape
    if set(shape_lines) != {axis_line}:
        raise ValueError(
            f"`lines` should have the one axis {axis_line!r}, `axis_line`, but "
            f"its axes are {tuple(shape_lines)}."
        )

    wavelength = lines.inputs.components["wavelength"]
    ion = _ions(lines, axis_ion=axis_ion)

    # a line emits for the one ion it belongs to
    ratio_line = (lines.inputs.components["ion"] == ion) * lines.outputs

    # the velocities of an ion are measured from its brightest line
    wavelength_rest = wavelength[np.argmax(ratio_line, axis=axis_line)]

    coordinates = coordinates_level_4(
        field=field,
        velocity_max=velocity_max,
        pitch_field=pitch_field,
        pitch_velocity=pitch_velocity,
        wavelength_rest=wavelength_rest,
        axis_velocity=axis_velocity,
        axis_field_x=axis_field_x,
        axis_field_y=axis_field_y,
    )

    if system is None or channel is None:
        model = esis.flights.f1.optics.distortion_fit(axis_channel=axis_channel)

        if system is None:
            system = model.system.linearize(
                wavelength=_wavelength_linearized(
                    wavelength=wavelength,
                    velocity=coordinates.velocity,
                    axis_line=axis_line,
                ),
            )

        if channel is None:
            channel = model.camera.channel

    return ctis.instruments.OptikaInstrument(
        system=system,
        coordinates_scene=coordinates,
        channel=channel,
        axis_channel=axis_channel,
        axis_wavelength=axis_velocity,
        axis_scene_xy=(axis_field_x, axis_field_y),
        axis_ion=axis_ion,
        axis_line=axis_line,
        wavelength_line=wavelength,
        ratio_line=ratio_line,
        where_sensor=where_sensor,
        ion=ion,
    )
