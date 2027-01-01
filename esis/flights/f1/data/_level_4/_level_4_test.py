import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import ctis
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


def _lines(axis: str = "line") -> na.FunctionArray:
    """
    Return made-up spectral lines, so that a test runs without CHIANTI.

    They are laid out as :func:`esis.flights.f1.spectrum.lines` lays them
    out. Two of the four ions emit two lines each, and the brightest line of
    the ion ``"O 4"`` is not its first.

    Parameters
    ----------
    axis
        The logical axis which separates the lines.
    """
    return na.FunctionArray(
        inputs=na.CartesianNdVectorArray(
            components=dict(
                wavelength=na.ScalarArray(
                    ndarray=[584.3, 608.4, 609.79, 609.83, 624.9, 629.7] * u.AA,
                    axes=axis,
                ),
                ion=na.ScalarArray(
                    ndarray=np.array(["He 1", "O 4", "Mg 10", "O 4", "Mg 10", "O 5"]),
                    axes=axis,
                ),
            ),
        ),
        outputs=na.ScalarArray(
            ndarray=np.array([1, 0.5, 1, 1, 0.5, 1]),
            axes=axis,
        ),
    )


_grid = dict(
    field=12 * u.arcsec,
    velocity_max=70 * u.km / u.s,
    pitch_field=3 * u.arcsec,
    pitch_velocity=35 * u.km / u.s,
)
"""A small, coarse grid, so that a test images in a few seconds."""

_ratio_line = np.array(
    [
        [1, 0, 0, 0, 0, 0],
        [0, 0.5, 0, 1, 0, 0],
        [0, 0, 1, 0, 0.5, 0],
        [0, 0, 0, 0, 0, 1],
    ]
)
"""The ratios of :func:`_lines` for each ion, in the order of their first line."""

_wavelength_rest = [584.3, 609.83, 609.79, 629.7] * u.AA
"""The brightest line of each ion of :func:`_lines`."""

_ion = ["He 1", "O 4", "Mg 10", "O 5"]
"""The ions of :func:`_lines`, in the order of their first line."""


@pytest.fixture(scope="module")
def instrument() -> ctis.instruments.OptikaInstrument:
    """Model the made-up lines once, for every test which images with it."""
    return esis.flights.f1.data.instrument_level_4(lines=_lines(), **_grid)


def _scene(
    instrument: ctis.instruments.OptikaInstrument,
    index: dict[str, int | slice | na.AbstractScalar],
) -> na.ScalarArray:
    """
    Make a scene which is uniform in some of its cells and dark in the rest.

    Parameters
    ----------
    instrument
        The model the scene is for.
    index
        The cells which are lit, as an index of the scene.
    """
    axes = (instrument.axis_wavelength, *instrument.axis_scene_xy)
    shape = instrument.coordinates_scene.cell_centers(axes).shape
    unit = u.photon / u.s / u.cm**2 / u.arcsec**2 / u.AA
    result = na.ScalarArray.zeros(shape) * unit
    result[index] = 1 * unit
    return result


def test_instrument_level_4(instrument: ctis.instruments.OptikaInstrument) -> None:
    """Each ion has one scene, and each line belongs to its ion."""
    lines = _lines()
    assert isinstance(instrument, ctis.instruments.OptikaInstrument)
    assert isinstance(instrument.system, optika.systems.AbstractLinearSystem)

    coordinates = instrument.coordinates_scene
    assert isinstance(coordinates, na.DopplerPositionalVectorArray)
    assert coordinates.shape == dict(ion=4, velocity=5, field_x=5, field_y=5)
    rest = na.ScalarArray(_wavelength_rest, axes="ion")
    assert np.all(coordinates.wavelength_rest == rest)

    assert instrument.axis_channel == "channel"
    assert instrument.axis_wavelength == "velocity"
    assert instrument.axis_scene_xy == ("field_x", "field_y")
    assert instrument.axis_ion == "ion"
    assert instrument.axis_line == "line"
    assert instrument.num_channel == 4
    assert instrument.channel.shape == dict(channel=4)
    assert instrument.where_sensor is None
    assert np.all(instrument.ion == na.ScalarArray(np.array(_ion), axes="ion"))

    assert np.all(instrument.wavelength_line == lines.inputs.components["wavelength"])
    ratio_line = instrument.ratio_line.ndarray_aligned(("ion", "line"))
    assert np.array_equal(ratio_line, _ratio_line)


@pytest.mark.parametrize("ion", _ion)
def test_instrument_level_4_image(
    instrument: ctis.instruments.OptikaInstrument,
    ion: str,
) -> None:
    """
    The scene of an ion, found by its name, is imaged where each of its lines lands.

    Parameters
    ----------
    ion
        The ion which is lit.
    """
    index_ion = np.argmax(instrument.ion == ion, axis="ion")
    scene = _scene(instrument, index_ion)
    image = instrument.image(scene, noise=False).outputs
    assert image.shape == dict(channel=4, detector_x=2048, detector_y=1040)

    # where the middle of the grid lands on each sensor, for each line
    center = na.SpectralPositionalVectorArray(
        wavelength=instrument.wavelength_line,
        position=na.Cartesian2dVectorArray(0, 0) * u.arcsec,
    )
    landed = instrument.system.distortion.distort(center).position

    # The grid is 16 pixels across and its velocities span 8 more along the
    # dispersion, so all the light of a line lands this close to its middle.
    radius = 20 * u.pix
    pixel = na.indices(image.shape)
    near = np.abs(pixel["detector_x"] * u.pix - landed.x) < radius
    near = near & (np.abs(pixel["detector_y"] * u.pix - landed.y) < radius)

    emits = instrument.ratio_line[index_ion] > 0
    lit = image > 0
    assert np.all(np.any(near & emits, axis="line") | ~lit)
    assert np.all(np.any(near & lit, axis=("detector_x", "detector_y")) | ~emits)


def test_instrument_level_4_where_sensor(
    instrument: ctis.instruments.OptikaInstrument,
) -> None:
    """A pixel which the model does not account for is given no light."""
    where_sensor = na.ScalarArray.ones(dict(detector_x=2048, detector_y=1040)) > 0
    where_sensor[dict(detector_x=slice(None, 1024))] = False

    result = esis.flights.f1.data.instrument_level_4(
        lines=_lines(),
        system=instrument.system,
        where_sensor=where_sensor,
        **_grid,
    )
    assert result.system is instrument.system
    assert result.where_sensor is where_sensor

    scene = _scene(result, dict())
    image = result.image(scene, noise=False).outputs
    assert np.all(image[dict(detector_x=slice(None, 1024))] == 0)
    assert np.all(image.sum(("detector_x", "detector_y")) > 0)


def test_instrument_level_4_axes() -> None:
    """Every axis of the model can be named."""
    result = esis.flights.f1.data.instrument_level_4(
        lines=_lines(axis="l"),
        axis_channel="c",
        axis_ion="i",
        axis_line="l",
        axis_velocity="v",
        axis_field_x="x",
        axis_field_y="y",
        **_grid,
    )
    assert result.coordinates_scene.shape == dict(i=4, v=5, x=5, y=5)
    assert result.channel.shape == dict(c=4)
    assert np.all(result.ion == na.ScalarArray(np.array(_ion), axes="i"))
    assert np.array_equal(result.ratio_line.ndarray_aligned(("i", "l")), _ratio_line)

    scene = _scene(result, dict())
    image = result.image(scene, noise=False).outputs
    assert image.shape == dict(c=4, detector_x=2048, detector_y=1040)
    assert np.all(image.sum(("detector_x", "detector_y")) > 0)


def test_instrument_level_4_lines_axis() -> None:
    """Lines which are not along the axis that is named are refused."""
    with pytest.raises(ValueError, match="`lines` should have the one axis 'line'"):
        esis.flights.f1.data.instrument_level_4(lines=_lines(axis="l"), **_grid)


def test_instrument_level_4_order(
    instrument: ctis.instruments.OptikaInstrument,
) -> None:
    """
    Lines given in another order are the same model.

    The ions follow their first line, and a scene which is as bright in every
    ion is imaged the same.
    """
    order = na.ScalarArray(np.array([5, 0, 3, 1, 4, 2]), axes="line")
    result = esis.flights.f1.data.instrument_level_4(
        lines=_lines()[dict(line=order)],
        **_grid,
    )
    assert result.ion.ndarray.tolist() == ["O 5", "He 1", "O 4", "Mg 10"]

    image = instrument.image(_scene(instrument, dict()), noise=False).outputs
    image_result = result.image(_scene(result, dict()), noise=False).outputs
    assert np.abs(image_result - image).max() < 1e-9 * image.max()


def test_instrument_level_4_one_line() -> None:
    """One spectral line is enough to make a model."""
    result = esis.flights.f1.data.instrument_level_4(
        lines=_lines()[dict(line=slice(5, 6))],
        **_grid,
    )
    assert result.ion.ndarray.tolist() == ["O 5"]
    assert result.coordinates_scene.shape["ion"] == 1

    image = result.image(_scene(result, dict()), noise=False).outputs
    assert np.all(image.sum(("detector_x", "detector_y")) > 0)


def test_instrument_level_4_channel(
    instrument: ctis.instruments.OptikaInstrument,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A system given with the names of its channels needs no model of the flight."""
    monkeypatch.setattr(esis.flights.f1.optics, "distortion_fit", None)

    channel = na.ScalarArray(np.array(["a", "b", "c", "d"]), axes="channel")
    result = esis.flights.f1.data.instrument_level_4(
        lines=_lines(),
        system=instrument.system,
        channel=channel,
        **_grid,
    )
    assert result.system is instrument.system
    assert result.channel is channel

    image = result.image(_scene(result, dict()), noise=False).outputs
    assert np.all(image.sum(("detector_x", "detector_y")) > 0)
