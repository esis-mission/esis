import collections.abc
import dataclasses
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
def test_rulings_science(design: Callable[..., esis.optics.Instrument]) -> None:
    """
    Check the rulings of the science gratings of every EUV design of ESIS-II.

    They should have the quoted facet angles, and be blazed into the order the
    gratings are designed for, so the grooves send more of the light at both
    target lines into that order than into the opposite one, which the
    antiblaze facets blaze.
    """
    result = design(num_distribution=0)
    rulings = result.grating.rulings
    assert isinstance(rulings, optika.rulings.BlazedRulings)
    assert rulings.angle_blaze == _instruments.angle_blaze
    assert rulings.angle_antiblaze == _instruments.angle_antiblaze

    wavelength = na.ScalarArray(
        ndarray=u.Quantity(
            [esis.flights.f2.wavelength_Ne_VII, esis.flights.f2.wavelength_Si_XII]
        ),
        axes="wavelength",
    )
    rays = optika.rays.RayVectorArray(
        wavelength=wavelength,
        position=na.Cartesian3dVectorArray() * u.mm,
        direction=na.Cartesian3dVectorArray(0, 0, 1),
    )
    normal = na.Cartesian3dVectorArray(0, 0, -1)
    efficiency = rulings.efficiency(rays=rays, normal=normal)
    opposite = dataclasses.replace(
        rulings,
        diffraction_order=-rulings.diffraction_order,
    )
    efficiency_opposite = opposite.efficiency(rays=rays, normal=normal)
    assert np.all(efficiency > 2 * efficiency_opposite)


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
