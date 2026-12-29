import types
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import fiasco
import esis
from esis.flights.f1 import spectrum

_unit_radiance = u.erg / u.cm**2 / u.sr / u.s


def _database() -> bool:
    """Whether the CHIANTI database has been downloaded on this machine."""
    try:
        return len(fiasco.list_ions()) > 0
    except Exception:  # pragma: nocover
        return False


needs_database = pytest.mark.skipif(
    not _database(),
    reason="the CHIANTI database is not available",
)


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


def _transitions(**kwargs: object) -> na.FunctionArray:
    """
    Return made-up transitions, so that a test runs without CHIANTI.

    They are laid out as :func:`utu.spectrum.lines` lays them out, and the
    transition of the ion ``"D 4"`` emits nothing.
    """
    return na.FunctionArray(
        inputs=na.CartesianNdVectorArray(
            components=dict(
                wavelength=na.ScalarArray([620, 600, 610, 605, 615] * u.AA, axes="l"),
                ion=na.ScalarArray(
                    ndarray=np.array(["A 1", "A 1", "B 2", "A 1", "D 4"]),
                    axes="l",
                ),
            ),
        ),
        outputs=na.ScalarArray(
            ndarray=[3, 6, 5, 0.3, 0] * u.erg / u.s / u.cm**2,
            axes="l",
        ),
    )


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """
    Replace the transitions of CHIANTI by made-up ones.

    Returns a plasma to compute the lines of, so that nothing reads the
    CHIANTI database.
    """
    module = esis.flights.f1.spectrum._lines
    monkeypatch.setattr(module, "_transitions", _transitions)
    monkeypatch.setattr(module, "_version_chianti", lambda: "none")
    temperature = na.geomspace(1e5, 1e6, axis="t", num=3) * u.K
    return dict(
        temperature=temperature,
        emission_measure=1e26 / u.cm**5,
        axis_temperature="t",
        axis_line="l",
    )


def test_lines_made_up(made_up: dict[str, object]) -> None:
    result = spectrum.lines(ions=("A 1", "B 2"), **made_up)

    wavelength = result.inputs.components["wavelength"]
    ion = result.inputs.components["ion"]

    # the faintest line of the first ion is left out, and the rest are in
    # order of their wavelength
    assert result.shape == dict(l=3)
    assert np.all(wavelength.ndarray == [600, 610, 620] * u.AA)
    assert list(ion.ndarray) == ["A 1", "B 2", "A 1"]

    # the ratios are of photons, so the line at 620 A, with half the energy
    # of the brightest line of its ion at 600 A, has more than half its photons
    assert result.outputs.ndarray == pytest.approx([1, 1, 3 * 620 / (6 * 600)])


def test_lines_fraction_min_made_up(made_up: dict[str, object]) -> None:
    result = spectrum.lines(ions=("A 1", "B 2"), fraction_min=0.01, **made_up)
    wavelength = result.inputs.components["wavelength"]
    assert np.all(wavelength.ndarray == [600, 605, 610, 620] * u.AA)
    assert result.outputs.ndarray[1] == pytest.approx(0.3 * 605 / (6 * 600))


@pytest.mark.parametrize(
    argnames="ion",
    argvalues=[
        "C 3",
        "D 4",
    ],
)
def test_lines_ion_invalid(made_up: dict[str, object], ion: str) -> None:
    # an ion with no transition, and one whose transition emits nothing
    with pytest.raises(ValueError, match=f"The ion '{ion}' emits no line"):
        spectrum.lines(ions=("A 1", ion), **made_up)


@pytest.mark.parametrize(
    argnames="kwargs",
    argvalues=[
        dict(temperature=na.geomspace(1e5, 1e6, axis="t", num=3) * u.K),
        dict(emission_measure=1e26 / u.cm**5),
    ],
    ids=[
        "temperature",
        "emission_measure",
    ],
)
def test_lines_plasma_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="both be given or both be `None`"):
        spectrum.lines(**kwargs)


@needs_database
def test_lines() -> None:
    result = spectrum.lines()

    wavelength = result.inputs.components["wavelength"].ndarray
    ion = list(result.inputs.components["ion"].ndarray)
    ratio = result.outputs.ndarray

    # the seven lines which dominate the images, in order of wavelength
    assert ion == ["He 1", "O 3", "O 4", "Mg 10", "O 4", "Mg 10", "O 5"]
    assert np.all(np.diff(wavelength) > 0)

    # the wavelengths of the lines of this package are those of CHIANTI
    for index, line in (
        (0, spectrum.He_I),
        (3, spectrum.Mg_X),
        (5, spectrum.Mg_X_625),
        (6, spectrum.O_V),
    ):
        assert u.isclose(wavelength[index], line.wavelength, atol=1 * u.mAA)

    # the brightest line of each ion, and the weaker lines of O IV and Mg X,
    # each about half as bright
    assert np.all(ratio[[0, 1, 3, 4, 6]] == 1)
    assert 0.53 < ratio[2] < 0.55
    assert 0.50 < ratio[5] < 0.51


@needs_database
def test_lines_fraction_min() -> None:
    # a lower threshold lets in a second line of O III, at 597.8 A
    result = spectrum.lines(ions=("O 3",))
    result_faint = spectrum.lines(ions=("O 3",), fraction_min=0.05)
    assert result.shape == dict(line=1)
    assert result_faint.shape == dict(line=2)
    assert result_faint.outputs.ndarray[0] < 0.1
    assert result_faint.outputs.ndarray[1] == 1


@needs_database
def test_lines_shared_level() -> None:
    # the two lines of O IV decay from the same level, so a cooler plasma
    # and a hotter one emit them in the same ratio
    temperature = na.ScalarArray(10 ** np.array([5.0, 5.4]) * u.K, axes="t")
    ratio = []
    for weights in (np.array([1, 0]), np.array([0, 1])):
        result = spectrum.lines(
            ions=("O 4",),
            temperature=temperature,
            emission_measure=na.ScalarArray(weights * 1e26 / u.cm**5, axes="t"),
            axis_temperature="t",
        )
        assert result.shape == dict(line=2)
        ratio.append(result.outputs.ndarray[0])
    assert ratio[0] == pytest.approx(ratio[1], rel=1e-9)


@needs_database
def test_lines_pressure() -> None:
    # the two lines of Mg X decay from different levels, but ten times the
    # pressure hardly changes their ratio
    ratio = []
    for pressure in (1e15, 1e16):
        result = spectrum.lines(
            ions=("Mg 10",),
            pressure=pressure * u.K / u.cm**3,
        )
        assert result.shape == dict(line=2)
        ratio.append(result.outputs.ndarray[1])
    assert ratio[0] == pytest.approx(ratio[1], rel=1e-3)
    assert ratio[0] != ratio[1]
