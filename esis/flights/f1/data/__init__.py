"""The solar data captured during this flight."""

from ._fits import doi, path_directory, path_fits
from ._aia import path_aia
from ._sumer import path_sumer
from ._level_0 import level_0
from ._level_1 import level_1
from ._level_4 import coordinates_level_4, instrument_level_4
from . import synth

__all__ = [
    "doi",
    "path_directory",
    "path_fits",
    "path_aia",
    "path_sumer",
    "level_0",
    "level_1",
    "coordinates_level_4",
    "instrument_level_4",
    "synth",
]
