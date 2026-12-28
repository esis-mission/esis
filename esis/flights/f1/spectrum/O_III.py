r"""
Properties of the :math:`\text{O\,III}\;600\,\AA` spectral line.

It lies between :math:`\text{He\,I}\;584\,\AA` and the blend of
:math:`\text{O\,IV}` and :math:`\text{Mg\,X}` near :math:`609\,\AA`.
"""

import astropy.units as u

__all__ = [
    "wavelength",
]

wavelength = 599.590 * u.AA
"""Rest wavelength calculated by the Chianti Atomic Database :cite:p:`Dere1997`."""
