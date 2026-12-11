import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import esis
from esis.flights.f1.spectrum import O_V


@pytest.mark.parametrize(
    argnames="field,num_x,num_y",
    argvalues=[
        (86 * u.arcsec, 115, 115),
        (na.Cartesian2dVectorArray(30, 15) * u.arcsec, 40, 20),
    ],
)
@pytest.mark.parametrize(
    argnames="velocity_max,num_velocity",
    argvalues=[
        (210 * u.km / u.s, 24),
        (200 * u.km / u.s, 23),
    ],
)
def test_coordinates_level_4(
    field: u.Quantity | na.AbstractCartesian2dVectorArray,
    num_x: int,
    num_y: int,
    velocity_max: u.Quantity,
    num_velocity: int,
) -> None:
    """
    Check the shape, the pitch, and the extent of the grid.

    Parameters
    ----------
    field
        The width and height of the grid.
    num_x
        The number of cells expected along :math:`x`.
    num_y
        The number of cells expected along :math:`y`.
    velocity_max
        The largest speed of the grid.
    num_velocity
        The number of bins of velocity expected.
    """
    pitch_field = 0.75 * u.arcsec
    pitch_velocity = 17.5 * u.km / u.s
    result = esis.flights.f1.data.coordinates_level_4(
        field=field,
        velocity_max=velocity_max,
    )
    assert isinstance(result, na.DopplerPositionalVectorArray)
    assert np.all(result.wavelength_rest == O_V.wavelength)

    velocity = result.velocity.explicit
    assert velocity.shape == {"velocity": num_velocity + 1}
    assert np.allclose(np.diff(velocity.ndarray), pitch_velocity)
    assert np.allclose(velocity.mean().ndarray, 0 * u.km / u.s, atol=1e-9 * u.km / u.s)
    # the velocities come back from the wavelengths, so allow for rounding
    assert velocity.max().ndarray >= velocity_max * (1 - 1e-9)

    position = result.position.explicit
    x = position.x.ndarray_aligned(("field_x", "field_y"))
    y = position.y.ndarray_aligned(("field_x", "field_y"))
    assert position.shape == {"field_x": num_x + 1, "field_y": num_y + 1}
    assert np.allclose(np.diff(x, axis=0), pitch_field)
    assert np.allclose(np.diff(y, axis=1), pitch_field)
    assert np.allclose(x[0] + x[~0], 0 * u.arcsec, atol=1e-9 * u.arcsec)
    assert np.allclose(y[:, 0] + y[:, ~0], 0 * u.arcsec, atol=1e-9 * u.arcsec)


def test_coordinates_level_4_lines() -> None:
    """An array of rest wavelengths gives a grid for each line."""
    wavelength_rest = na.ScalarArray([584.3, 629.7] * u.AA, axes="line")
    result = esis.flights.f1.data.coordinates_level_4(
        field=10 * u.arcsec,
        wavelength_rest=wavelength_rest,
    )
    wavelength = result.wavelength
    assert wavelength.shape == {"line": 2, "velocity": 25}
    assert np.allclose(result.velocity[{"line": 0}], result.velocity[{"line": 1}])


@pytest.mark.parametrize(
    argnames="field",
    argvalues=[
        na.ScalarArray(30 * u.arcsec),
        na.Cartesian2dVectorArray(na.ScalarArray(30 * u.arcsec), 30 * u.arcsec),
    ],
)
def test_coordinates_level_4_named(
    field: na.AbstractScalar | na.AbstractCartesian2dVectorArray,
) -> None:
    """
    A field given as a named array gives the same grid as one given as a quantity.

    Parameters
    ----------
    field
        The width and height of the grid, 30 arcseconds.
    """
    result = esis.flights.f1.data.coordinates_level_4(field=field)
    expected = esis.flights.f1.data.coordinates_level_4(field=30 * u.arcsec)
    assert result.position.shape == expected.position.shape
    assert np.allclose(result.position.explicit, expected.position.explicit)


@pytest.mark.parametrize(
    argnames="kwargs",
    argvalues=[
        pytest.param(dict(field=0 * u.arcsec), id="field-zero"),
        pytest.param(dict(field=-5 * u.arcsec), id="field-negative"),
        pytest.param(
            dict(field=na.Cartesian2dVectorArray(10, -5) * u.arcsec),
            id="height-negative",
        ),
        pytest.param(
            dict(field=na.ScalarArray([10, 20] * u.arcsec, axes="field")),
            id="field-array",
        ),
        pytest.param(
            dict(field=10 * u.arcsec, velocity_max=-1 * u.km / u.s),
            id="velocity-negative",
        ),
    ],
)
def test_coordinates_level_4_error(kwargs: dict) -> None:
    """
    A field or a largest speed which is not a positive scalar is refused.

    Parameters
    ----------
    kwargs
        The arguments of :func:`esis.flights.f1.data.coordinates_level_4`.
    """
    with pytest.raises(ValueError):
        esis.flights.f1.data.coordinates_level_4(**kwargs)
