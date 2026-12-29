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

    They are laid out as :func:`utu.spectrum.lines` lays them out. The
    transition of the ion ``"D 4"`` emits nothing, and the intensity of that
    of the ion ``"E 5"`` is not a number.
    """
    return na.FunctionArray(
        inputs=na.CartesianNdVectorArray(
            components=dict(
                wavelength=na.ScalarArray(
                    ndarray=[620, 600, 610, 605, 615, 625] * u.AA,
                    axes="l",
                ),
                ion=na.ScalarArray(
                    ndarray=np.array(["A 1", "A 1", "B 2", "A 1", "D 4", "E 5"]),
                    axes="l",
                ),
            ),
        ),
        outputs=na.ScalarArray(
            ndarray=[3, 6, 5, 0.3, 0, np.nan] * u.erg / u.s / u.cm**2,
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
    monkeypatch.setattr(module, "_database", lambda: dict())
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


def test_lines_ions_repeated(made_up: dict[str, object]) -> None:
    # an ion given twice is counted once
    result = spectrum.lines(ions=("A 1", "A 1", "B 2"), **made_up)
    expected = spectrum.lines(ions=("A 1", "B 2"), **made_up)
    assert np.all(result.inputs == expected.inputs)
    assert np.all(result.outputs == expected.outputs)


def test_lines_units(
    made_up: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The cache is keyed on the numbers of a quantity and not on its units,
    # so the transitions are asked for in the same units, whichever units the
    # quantities are given in.
    given = []

    def transitions(**kwargs: object) -> na.FunctionArray:
        given.append(kwargs)
        return _transitions()

    module = esis.flights.f1.spectrum._lines
    monkeypatch.setattr(module, "_transitions", transitions)

    spectrum.lines(
        ions=("A 1", "B 2"),
        wavelength_min=58 * u.nm,
        wavelength_max=63.5 * u.nm,
        temperature=na.ScalarArray([0.1, 1] * u.MK, axes="t"),
        emission_measure=1e36 / u.m**5,
        pressure=1e21 * u.K / u.m**3,
        axis_temperature="t",
        axis_line="l",
    )

    (kwargs,) = given
    expected = dict(
        wavelength_min=580,
        wavelength_max=635,
        temperature=[1e5, 1e6],
        emission_measure=[1e26, 1e26],
        pressure=1e15,
    )
    for name, value in expected.items():
        assert not isinstance(kwargs[name], u.Quantity)
        assert kwargs[name] == pytest.approx(value)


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


def test_lines_not_finite(made_up: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="'E 5' cannot be computed at every"):
        spectrum.lines(ions=("A 1", "E 5"), **made_up)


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


@needs_database
def test_lines_ion_absent() -> None:
    # He I has no line this near O III 600 A
    with pytest.raises(ValueError, match="The ion 'He 1' emits no line"):
        spectrum.lines(
            ions=("He 1",),
            wavelength_min=599 * u.AA,
            wavelength_max=601 * u.AA,
        )


@needs_database
def test_lines_temperature_invalid() -> None:
    # CHIANTI does not say how much oxygen is O IV at a thousand kelvin
    with pytest.raises(ValueError, match="'O 4' cannot be computed at every"):
        spectrum.lines(
            ions=("O 4",),
            temperature=na.ScalarArray([1e3, 2.5e5] * u.K, axes="t"),
            emission_measure=1e26 / u.cm**5,
            axis_temperature="t",
        )
