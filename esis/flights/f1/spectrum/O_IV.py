r"""
Properties of the :math:`\text{O\,IV}\;610\,\AA` spectral line.

The stronger line of an :math:`\text{O\,IV}` doublet. The weaker is
:mod:`esis.flights.f1.spectrum.O_IV_608`. This one lies :math:`0.04\,\AA`
long of :math:`\text{Mg\,X}\;609\,\AA`, about a pixel of the sensors, so the
two are blended in the images.
"""

import astropy.units as u

__all__ = [
    "wavelength",
    "rate_decay",
]

wavelength = 609.830 * u.AA
"""Rest wavelength calculated by the Chianti Atomic Database :cite:p:`Dere1997`."""

rate_decay = 2.324e9 / u.s
"""
Rate at which the upper level of this line decays by emitting it,
calculated by the Chianti Atomic Database :cite:p:`Dere1997`.
"""
