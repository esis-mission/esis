import collections.abc
from typing import Callable
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import esis
from . import _instruments


def _assert_grating_certain(
    instrument: esis.optics.abc.AbstractInstrument,
    radius: bool = True,
) -> None:
    """
    Assert that the rulings of the grating, and optionally its radius, are certain.

    Their uncertainty is not known yet,
    so they should not carry over the uncertainty of the ESIS-I gratings.

    Parameters
    ----------
    instrument
        The instrument whose grating is checked.
    radius
        Whether to check the radius of curvature of the grating as well.
    """
    coefficients = instrument.grating.rulings.spacing.coefficients
    for power in coefficients:
        assert not isinstance(coefficients[power], na.AbstractUncertainScalarArray)
    if radius:
        assert not isinstance(
            instrument.grating.sag.radius, na.AbstractUncertainScalarArray
        )


@pytest.mark.parametrize(
    argnames="function",
    argvalues=[
        esis.flights.f2.optics.design_proposed,
        esis.flights.f2.optics.design_guess,
        esis.flights.f2.optics.design_single,
        esis.flights.f2.optics.design,
        esis.flights.f2.optics.design_visible,
    ],
)
def test_seed(
    function: collections.abc.Callable[..., esis.optics.Instrument],
) -> None:
    """
    Check that the same seed draws the same samples, and another seed others.

    Each design draws its samples by way of an ESIS-I design, which draws
    the placement of the sensors along with everything else.
    """
    result = function(num_distribution=11, seed=0).camera.sensor.translation
    again = function(num_distribution=11, seed=0).camera.sensor.translation
    other = function(num_distribution=11, seed=1).camera.sensor.translation

    for component in result.components:
        a = result.components[component]
        assert np.all(again.components[component] == a), component
        assert np.all(other.components[component].distribution != a.distribution)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_proposed(num_distribution: int):
    result = esis.flights.f2.optics.design_proposed(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    _assert_grating_certain(result, radius=False)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_guess(num_distribution: int):
    result = esis.flights.f2.optics.design_guess(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    _assert_grating_certain(result)


def test_design_guess_nominal_geometry():
    """
    Check that the grating of an uncertain instrument fits its nominal geometry.

    The nominal geometry is the geometry of the instrument without samples.
    """
    certain = esis.flights.f2.optics.design_guess(num_distribution=0)
    uncertain = esis.flights.f2.optics.design_guess(num_distribution=11)
    coefficients = uncertain.grating.rulings.spacing.coefficients
    coefficients_certain = certain.grating.rulings.spacing.coefficients
    for power in coefficients:
        assert np.all(np.isclose(coefficients[power], coefficients_certain[power]))
    radius = uncertain.grating.sag.radius
    assert np.all(np.isclose(radius, certain.grating.sag.radius))


@pytest.mark.parametrize(
    "design",
    [
        esis.flights.f2.optics.design_guess,
        esis.flights.f2.optics.design_single,
        esis.flights.f2.optics.design,
        esis.flights.f2.optics.design_visible,
    ],
)
def test_timedelta_exposure(design: Callable[..., esis.optics.Instrument]):
    """Check that every design of ESIS-II, down to its sensor, exposes for 1.2 s."""
    result = design(num_distribution=0)
    assert result.camera.timedelta_exposure == 1.2 * u.s
    assert result.system.sensor.timedelta_exposure == 1.2 * u.s


@pytest.mark.parametrize(
    "design",
    [
        esis.flights.f2.optics.design_guess,
        esis.flights.f2.optics.design_single,
        esis.flights.f2.optics.design,
        esis.flights.f2.optics.design_visible,
    ],
)
def test_primary_specifications(design: Callable[..., esis.optics.Instrument]):
    """
    Check the specifications of the primary mirror of every design of ESIS-II.

    They are those of the figure and the finish on revision A of the drawing
    of the mirror.
    """
    primary = design(num_distribution=0).primary_mirror
    sag = primary.sag
    assert sag.parameters_slope_error.step_size == 10 * u.mm
    assert sag.parameters_slope_error.kernel_size == 5 * u.mm
    assert sag.parameters_roughness.period_min == 0.01 * u.mm
    assert sag.parameters_roughness.period_max == 10 * u.mm
    assert sag.parameters_microroughness.period_min == 1.6 * u.um
    assert sag.parameters_microroughness.period_max == 70 * u.um
    assert primary.slope_error == 0.5 * u.urad
    assert primary.roughness == 1.6 * u.nm
    assert primary.microroughness == 1 * u.nm


@pytest.mark.parametrize(
    "design",
    [
        esis.flights.f2.optics.design_proposed,
        esis.flights.f2.optics.design_guess,
        esis.flights.f2.optics.design_single,
        esis.flights.f2.optics.design,
    ],
)
def test_efficiency_groove(design: Callable[..., esis.optics.Instrument]):
    """
    Check the groove efficiency of every EUV design of ESIS-II.

    The grooves should send the quoted fraction of the light into first
    order at both target lines, at an angle of incidence it was not given at.
    """
    result = design(num_distribution=0)
    wavelength = na.ScalarArray(
        ndarray=u.Quantity(
            [esis.flights.f2.wavelength_Ne_VII, esis.flights.f2.wavelength_Si_XII]
        ),
        axes="wavelength",
    )
    angle = 5 * u.deg
    rays = optika.rays.RayVectorArray(
        wavelength=wavelength,
        direction=na.Cartesian3dVectorArray(np.sin(angle), 0, np.cos(angle)),
    )
    efficiency = result.grating.rulings.efficiency(
        rays=rays,
        normal=na.Cartesian3dVectorArray(0, 0, -1),
    )
    assert np.all(efficiency == _instruments.efficiency_groove)


@pytest.mark.parametrize(
    "design",
    [
        esis.flights.f2.optics.design_proposed,
        esis.flights.f2.optics.design_guess,
        esis.flights.f2.optics.design_single,
        esis.flights.f2.optics.design,
    ],
)
def test_thickness_substrate(design: Callable[..., esis.optics.Instrument]) -> None:
    """
    Check the substrates of every EUV design of ESIS-II.

    The gratings are 10 mm thick, as on their drawing, and the primary mirror
    30 mm.
    """
    result = design(num_distribution=0)
    assert result.grating.material.substrate.thickness == 10 * u.mm
    assert result.primary_mirror.material.substrate.thickness == 30 * u.mm


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_single(num_distribution: int):
    result = esis.flights.f2.optics.design_single(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    _assert_grating_certain(result)


def _radius_spot(instrument: esis.optics.abc.AbstractInstrument) -> u.Quantity:
    """Measure the RMS spot radius, averaged over the field of view and both lines."""
    rays = instrument.system.rayfunction(
        wavelength=instrument.wavelength_physical,
        field=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("field_x", "field_y"),
            num=3,
            centers=True,
        ),
        pupil=na.Cartesian2dVectorLinearSpace(
            start=-1,
            stop=1,
            axis=na.Cartesian2dVectorArray("pupil_x", "pupil_y"),
            num=21,
            centers=True,
        ),
        efficiency=False,
    )
    position = rays.outputs.position
    unvignetted = na.as_named_array(rays.outputs.unvignetted)
    x = np.where(unvignetted, position.x, np.nan)
    y = np.where(unvignetted, position.y, np.nan)
    axis = ("pupil_x", "pupil_y")
    variance = np.nanvar(x, axis=axis) + np.nanvar(y, axis=axis)
    return np.nanmean(np.sqrt(variance)).ndarray


def test_design_single_mounts():
    """
    Check the image is centered and in focus where the mounts put things.

    With the detectors and gratings where the mounts put them, the image is
    centered on the detector and in focus there.
    """
    design = esis.flights.f2.optics.design_single(num_distribution=0)
    sensor = design.camera.sensor
    assert sensor.distance_radial == 107.25 * u.mm

    # the two lines straddle the middle of the detector, at the separation
    # the dispersion of the gratings gives them
    position = design.position_line()
    x = position.x.ndarray
    assert np.abs(x.mean()) < 10 * u.um
    assert np.allclose(np.abs(x), 7.367 * u.mm, atol=10 * u.um)
    assert np.all(np.abs(position.y.ndarray) < 1 * u.um)

    # moving the detectors either way along z only blurs the image
    radius = _radius_spot(design)
    assert radius < 1.8 * u.um
    z = sensor.translation.z
    for dz in [-50, 50] * u.um:
        moved = design.replace(
            camera=design.camera.replace(
                sensor=sensor.replace(translation=sensor.translation.replace(z=z + dz)),
            ),
        )
        assert _radius_spot(moved) > radius


def test_design_single_filter_clear():
    """Check the filters, where the mounts put them, stop none of the light."""
    system = esis.flights.f2.optics.design_single(num_distribution=0).system
    names = [surface.name for surface in system.surfaces_all]
    rays = system.raytrace(efficiency=False).outputs
    unvignetted = na.as_named_array(rays.unvignetted)
    reaching = unvignetted[dict(surface=names.index("grating"))]
    passing = unvignetted[dict(surface=names.index("filter"))]
    assert np.any(reaching)
    assert np.all(passing == reaching)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_single_filter_normal(num_distribution: int):
    """Check each filter faces along the designed line from grating to detector."""
    design = esis.flights.f2.optics.design_single(num_distribution=num_distribution)
    t_system = design.transformation
    zero = na.Cartesian3dVectorArray() * u.mm
    unit_z = na.Cartesian3dVectorArray(0, 0, 1) * u.mm
    filt = design.filter.transformation
    normal = t_system(filt(unit_z)) - t_system(filt(zero))
    grating = t_system(design.grating.transformation(zero))
    sensor = t_system(design.camera.sensor.transformation(zero))
    beam = sensor - grating
    cos = (normal @ beam) / (normal.length * beam.length)
    angle = np.arccos(np.minimum(cos, 1)).to(u.arcsec)
    assert not isinstance(design.filter.yaw, na.AbstractUncertainScalarArray)
    assert np.all(na.nominal(angle) < 1e-3 * u.arcsec)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design(num_distribution: int):
    result = esis.flights.f2.optics.design(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    _assert_grating_certain(result)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_visible(num_distribution: int):
    result = esis.flights.f2.optics.design_visible(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert isinstance(result.grating.rulings, optika.rulings.SawtoothRulings)

    euv = esis.flights.f2.optics.design(
        num_distribution=num_distribution,
    )
    ratio = esis.flights.f2.wavelength_HeNe / (
        (esis.flights.f2.wavelength_Ne_VII + esis.flights.f2.wavelength_Si_XII) / 2
    )
    ratio = ratio.to(u.dimensionless_unscaled)
    coefficients = result.grating.rulings.spacing.coefficients
    coefficients_euv = euv.grating.rulings.spacing.coefficients
    for power in coefficients:
        assert np.all(np.isclose(coefficients[power], ratio * coefficients_euv[power]))
