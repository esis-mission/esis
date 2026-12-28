r"""
Properties of the :math:`\text{O\,IV}\;608\,\AA` spectral line.

The weaker line of an :math:`\text{O\,IV}` doublet. The stronger is
:mod:`esis.flights.f1.spectrum.O_IV`. Both decay from the same level,
so one outshines the other by the same factor everywhere on the Sun.
"""

import astropy.units as u
from . import O_IV

__all__ = [
    "wavelength",
    "rate_decay",
    "ratio_photons",
]

wavelength = 608.397 * u.AA
"""Rest wavelength calculated by the Chianti Atomic Database :cite:p:`Dere1997`."""

rate_decay = 1.251e9 / u.s
"""
Rate at which the upper level of this line decays by emitting it,
calculated by the Chianti Atomic Database :cite:p:`Dere1997`.
"""

ratio_photons = (rate_decay / O_IV.rate_decay).to_value(u.dimensionless_unscaled)
r"""
The photons which this line emits for each photon of
:math:`\text{O\,IV}\;610\,\AA`.

The two lines share their upper level, so this is the ratio of their rates
of decay, whatever the temperature and the density of the plasma.
"""
