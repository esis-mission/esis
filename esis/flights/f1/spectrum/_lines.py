"""The spectral lines observed during this flight, computed from CHIANTI."""

from typing import Sequence
import pathlib
import numpy as np
import astropy.units as u
import named_arrays as na
import fiasco
import utu
import esis
from esis._caching import versions

__all__ = [
    "lines",
]


def lines(
    ions: Sequence[str] = ("He 1", "O 3", "O 4", "Mg 10", "O 5"),
    wavelength_min: u.Quantity = 580 * u.AA,
    wavelength_max: u.Quantity = 635 * u.AA,
    fraction_min: float = 0.1,
    temperature: None | na.AbstractScalar = None,
    emission_measure: None | na.AbstractScalar = None,
    pressure: u.Quantity = 1e15 * u.K / u.cm**3,
    abundance: str = "sun_coronal_2012_schmelz_ext",
    axis_temperature: str = "temperature",
    axis_line: str = "line",
) -> na.FunctionArray[na.CartesianNdVectorArray, na.ScalarArray]:
    r"""
    Compute the brightest spectral lines of the ions observed during this flight.

    The lines are computed from the CHIANTI atomic database
    :cite:p:`Dere1997` with :func:`utu.spectrum.lines`,
    and each is given with the photons it emits for each photon of the
    brightest line of its ion.
    The lines of an ion are emitted by the same plasma, so they are images
    of one scene at several wavelengths, in these ratios.

    The defaults give the seven lines which dominate the images of this
    flight, emitted by the quiet Sun:
    :math:`\text{He\,I}\;584\,\AA`,
    :math:`\text{O\,III}\;600\,\AA`,
    :math:`\text{O\,IV}\;608` and :math:`610\,\AA`,
    :math:`\text{Mg\,X}\;610` and :math:`625\,\AA`,
    and :math:`\text{O\,V}\;630\,\AA`.

    Parameters
    ----------
    ions
        The ions to compute the lines of, named as :mod:`fiasco` names them.
    wavelength_min
        The shortest wavelength of the lines to compute.
    wavelength_max
        The longest wavelength of the lines to compute.
    fraction_min
        The photons which a line must emit for each photon of the brightest
        line of its ion to be included.
        The default includes the lines brighter than a tenth of the brightest
        line of their ion.
    temperature
        The temperatures of the plasma, along `axis_temperature`.
        If :obj:`None` (the default), the temperatures of the quiet Sun, and
        `emission_measure` must be :obj:`None` as well, see the notes.
    emission_measure
        How much plasma there is at each temperature,
        :math:`\int n_e n_H \, dh`, along `axis_temperature`,
        as :func:`utu.spectrum.lines` takes it.
        If :obj:`None` (the default), the emission measure of the quiet Sun,
        and `temperature` must be :obj:`None` as well, see the notes.
    pressure
        The constant pressure of the plasma, :math:`n_e T`,
        which sets the density of its electrons at each temperature.
    abundance
        The abundances of the elements, by their name in :mod:`fiasco`.
        The default is the abundances of the corona measured by
        :cite:t:`Schmelz2012`.
    axis_temperature
        The name of the axis of `temperature` and `emission_measure`.
    axis_line
        The name of the axis along the lines of the result.

    Returns
    -------
    :
        The lines, along `axis_line`, in order of their wavelength.
        The inputs are laid out as :func:`utu.spectrum.lines` lays them out,
        a vector of the rest wavelength and the ion of each line,
        and the outputs are the photons which each line emits for each photon
        of the brightest line of its ion, so the output of that line is 1.

    Raises
    ------
    ValueError
        If only one of `temperature` and `emission_measure` is given,
        or if one of the ions emits no line between `wavelength_min` and
        `wavelength_max`.

    Notes
    -----
    The quiet Sun of the defaults is the differential emission measure of
    the quiet Sun in the CHIANTI database, which was found from the
    average quiet Sun of :cite:t:`Vernazza1978`.
    It is tabulated at temperatures evenly spaced in their logarithm,
    and the emission measure at each is the differential emission measure
    across the bin around it.

    Two lines which decay from the same level, as the two of
    :math:`\text{O\,IV}` do, are emitted in the same ratio by any plasma.
    The ratio of any other two depends on the temperatures and the pressure
    of the plasma: hardly for the two lines of :math:`\text{Mg\,X}`,
    and by more than a factor of two for some of the lines of
    :math:`\text{O\,IV}` which the default of `fraction_min` leaves out.

    The lines of the defaults take about ten seconds to compute, so they are
    cached with ``esis.memory``.

    Examples
    --------
    Print the lines of the defaults, with the ion and the rest wavelength of
    each, and the photons it emits for each photon of the brightest line of
    its ion.

    .. jupyter-execute::

        import esis

        lines = esis.flights.f1.spectrum.lines()

        wavelength = lines.inputs.components["wavelength"]
        ion = lines.inputs.components["ion"]

        for i in range(lines.shape["line"]):
            index = dict(line=i)
            print(
                f"{ion[index].ndarray:<5}"
                f" {wavelength[index].ndarray:8.3f}"
                f" {lines.outputs[index].ndarray:.4f}"
            )
    """
    if (temperature is None) != (emission_measure is None):
        raise ValueError(
            "`temperature` and `emission_measure` describe one plasma, so "
            "they should both be given or both be `None`, but only one of "
            "them is given."
        )
    if temperature is None:
        temperature, emission_measure = _quiet_sun(axis=axis_temperature)

    temperature = temperature.explicit
    emission_measure = na.broadcast_to(emission_measure, temperature.shape)

    transitions = _transitions(
        ions=list(ions),
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        temperature=temperature.ndarray,
        emission_measure=emission_measure.ndarray,
        pressure=pressure,
        abundance=abundance,
        versions=versions("fiasco", "utu") | dict(chianti=_version_chianti()),
        axis_temperature=axis_temperature,
        axis_line=axis_line,
    )

    wavelength = transitions.inputs.components["wavelength"]
    ion = transitions.inputs.components["ion"]

    # the energy of a photon is in inverse proportion to its wavelength, so
    # this is in proportion to the photons of each transition
    photons = transitions.outputs * wavelength

    ratio = 0
    for name in ions:
        where = ion == name
        photons_ion = photons[where]
        if photons_ion.size == 0 or not photons_ion.max().ndarray > 0:
            raise ValueError(
                f"The ion {name!r} emits no line between {wavelength_min} "
                f"and {wavelength_max}."
            )
        ratio = ratio + where * (photons / photons_ion.max())
    ratio = ratio.to(u.dimensionless_unscaled).value

    result = na.FunctionArray(
        inputs=transitions.inputs,
        outputs=ratio,
    )
    result = result[ratio > fraction_min]

    order = np.argsort(result.inputs.components["wavelength"], axis=axis_line)

    return result[order]


def _version_chianti() -> str:
    """Return the version of the CHIANTI database which :mod:`fiasco` reads."""
    from fiasco.util import read_chianti_version

    return str(read_chianti_version(fiasco.defaults["ascii_dbase_root"]))


def _quiet_sun(axis: str) -> tuple[na.ScalarArray, na.ScalarArray]:
    """
    Read the temperatures of the quiet Sun and its emission measure at each.

    They are those of the differential emission measure of the quiet Sun in
    the CHIANTI database, a table of the logarithms of the temperature and
    of the differential emission measure.

    Parameters
    ----------
    axis
        The name of the axis of the temperatures.
    """
    path = pathlib.Path(fiasco.defaults["ascii_dbase_root"]) / "dem/quiet_sun.dem"

    rows = []
    for row in path.read_text().splitlines():
        fields = row.split()
        # the table ends at a row which holds -1 alone, and notes follow it
        if fields == ["-1"]:
            break
        rows.append([float(field) for field in fields])
    log_temperature, log_dem = np.array(rows).T

    temperature = 10**log_temperature * u.K
    dem = 10**log_dem / (u.cm**5 * u.K)

    # the differential emission measure is for each kelvin, and the width of
    # each bin is known in the logarithm of the temperature
    width = temperature * np.log(10) * np.gradient(log_temperature)
    emission_measure = (dem * width).to(1 / u.cm**5)

    return (
        na.ScalarArray(temperature, axes=axis),
        na.ScalarArray(emission_measure, axes=axis),
    )


@esis.memory.cache
def _transitions(
    ions: list[str],
    wavelength_min: u.Quantity,
    wavelength_max: u.Quantity,
    temperature: u.Quantity,
    emission_measure: u.Quantity,
    pressure: u.Quantity,
    abundance: str,
    versions: dict[str, None | str],
    axis_temperature: str,
    axis_line: str,
) -> na.FunctionArray:
    """
    Compute and remember every transition of some ions between two wavelengths.

    They take seconds for each ion, so they are cached. Everything they
    depend on is an argument, so that it is part of the key the cache is
    looked up by.
    ``versions`` is not read here: it holds the versions of :mod:`fiasco`,
    :mod:`utu`, and the CHIANTI database, any of which can change the result.

    Returns the transitions as :func:`utu.spectrum.lines` returns them,
    with the intensity of each as the output.

    Parameters
    ----------
    ions
        The ions to compute the transitions of.
    wavelength_min
        The shortest wavelength of the transitions to compute.
    wavelength_max
        The longest wavelength of the transitions to compute.
    temperature
        The temperatures of the plasma.
    emission_measure
        The emission measure of the plasma at each temperature.
    pressure
        The constant pressure of the plasma.
    abundance
        The abundances, by their name in :mod:`fiasco`.
    versions
        The versions of the packages and the database the result depends on.
    axis_temperature
        The name of the axis of temperature.
    axis_line
        The name of the axis along the transitions.
    """
    t = na.ScalarArray(temperature, axes=axis_temperature)

    return utu.spectrum.lines(
        temperature=t,
        density=pressure / t,
        emission_measure=na.ScalarArray(emission_measure, axes=axis_temperature),
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        ions=ions,
        abundance=abundance,
        axis_temperature=axis_temperature,
        axis=axis_line,
    )
