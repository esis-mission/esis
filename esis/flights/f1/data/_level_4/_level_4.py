import numpy as np
import astropy.units as u
import named_arrays as na
from ...spectrum import O_V

__all__ = [
    "coordinates_level_4",
]

_tolerance = 1e-9
"""
How far a ratio of an extent to a pitch may be above a whole number and still
be taken as that number of cells, so that rounding does not add a cell.
"""


def _num(ratio: u.Quantity | float) -> int:
    """
    Return the least number of cells which span an extent, from its ratio to the pitch.

    Parameters
    ----------
    ratio
        The extent divided by the pitch of the cells.
    """
    ratio = u.Quantity(ratio).to_value(u.dimensionless_unscaled)
    return max(int(np.ceil(ratio - _tolerance)), 1)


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
    velocity_max
        The largest speed the grid holds, toward or away from the observer,
        which is widened to a whole number of bins.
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

    num_velocity = _num(2 * velocity_max / pitch_velocity)
    limit_velocity = num_velocity * pitch_velocity / 2
    velocity = na.linspace(
        start=-limit_velocity,
        stop=limit_velocity,
        axis=axis_velocity,
        num=num_velocity + 1,
    )

    num_x = _num(field.x / pitch_field)
    num_y = _num(field.y / pitch_field)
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
