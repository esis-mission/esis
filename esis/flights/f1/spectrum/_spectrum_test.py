import types
import pytest
import astropy.units as u
from esis.flights.f1 import spectrum

_unit_radiance = u.erg / u.cm**2 / u.sr / u.s


def _name(line: types.ModuleType) -> str:
    """Name a line by its module."""
    return line.__name__.rsplit(".", 1)[-1]


@pytest.mark.parametrize(
    argnames="line",
    argvalues=[
        spectrum.O_V,
        spectrum.Mg_X,
        spectrum.Mg_X_625,
        spectrum.He_I,
    ],
    ids=_name,
)
def test_radiance_by_context(line: types.ModuleType) -> None:
    # Vernazza & Reeves's coronal holes are fainter than their quiet Sun, and
    # their active regions brighter, in every one of these lines, so a value
    # copied into the wrong context breaks the order.
    assert line.radiance.unit.is_equivalent(_unit_radiance)
    assert line.radiance_coronal_hole.unit.is_equivalent(_unit_radiance)
    assert line.radiance_active_region.unit.is_equivalent(_unit_radiance)
    assert line.radiance_coronal_hole < line.radiance < line.radiance_active_region


@pytest.mark.parametrize(
    argnames="line",
    argvalues=[
        spectrum.O_V,
        spectrum.Mg_X_625,
    ],
    ids=_name,
)
def test_radiance_active_region_cds(line: types.ModuleType) -> None:
    # a weak active region, so brighter than the average quiet Sun and fainter
    # than the average active region
    radiance = line.radiance_active_region_cds
    assert radiance.unit.is_equivalent(_unit_radiance)
    assert line.radiance < radiance < line.radiance_active_region


@pytest.mark.parametrize(
    argnames="name",
    argvalues=[
        "radiance",
        "radiance_coronal_hole",
        "radiance_active_region",
    ],
)
def test_mg_x_doublet(name: str) -> None:
    # the 609 A line is the stronger of the doublet in every context
    assert getattr(spectrum.Mg_X, name) > getattr(spectrum.Mg_X_625, name)
    assert spectrum.Mg_X_625.wavelength > spectrum.Mg_X.wavelength


def test_mg_x_ratio_photons() -> None:
    # the upper levels of the doublet are populated nearly in proportion to
    # their statistical weights, 2 for the 625 A line and 4 for the 609 A line
    assert spectrum.Mg_X_625.ratio_photons == pytest.approx(1 / 2, rel=0.02)


@pytest.mark.parametrize(
    argnames="name",
    argvalues=[
        "radiance",
        "radiance_coronal_hole",
    ],
)
def test_mg_x_blend(name: str) -> None:
    # the 609 A line of Vernazza & Reeves holds O IV 610 as well, so their
    # doublet is further from even than that of Mg X alone
    ratio_radiance = spectrum.Mg_X_625.ratio_photons * (
        spectrum.Mg_X.wavelength / spectrum.Mg_X_625.wavelength
    )
    ratio = getattr(spectrum.Mg_X_625, name) / getattr(spectrum.Mg_X, name)
    assert ratio < ratio_radiance


def test_mg_x_blend_active_region() -> None:
    # in their active regions Mg X outshines O IV by the most, and the
    # doublet comes to within a percent of that of Mg X alone
    ratio_radiance = spectrum.Mg_X_625.ratio_photons * (
        spectrum.Mg_X.wavelength / spectrum.Mg_X_625.wavelength
    )
    ratio = (
        spectrum.Mg_X_625.radiance_active_region / spectrum.Mg_X.radiance_active_region
    )
    assert ratio.to_value(u.dimensionless_unscaled) == pytest.approx(
        ratio_radiance.to_value(u.dimensionless_unscaled),
        rel=0.01,
    )


def test_o_iv_doublet() -> None:
    # both lines decay from one level with the statistical weight 2, to the
    # levels of the ground term with the weights 2, for the 608 A line, and
    # 4, for the 610 A line, so the 608 A line is about half as bright
    assert spectrum.O_IV_608.wavelength < spectrum.O_IV.wavelength
    assert spectrum.O_IV_608.rate_decay < spectrum.O_IV.rate_decay
    assert spectrum.O_IV_608.ratio_photons == pytest.approx(1 / 2, rel=0.1)


@pytest.mark.parametrize(
    argnames="line",
    argvalues=[
        spectrum.O_III,
        spectrum.O_IV,
        spectrum.O_IV_608,
    ],
    ids=_name,
)
def test_wavelength_between(line: types.ModuleType) -> None:
    # these lines lie between the two brightest of the passband
    assert spectrum.He_I.wavelength < line.wavelength < spectrum.O_V.wavelength
