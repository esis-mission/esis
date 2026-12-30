import pytest
import numpy as np
import shapely
import astropy.units as u
import named_arrays as na
import optika
import esis
from . import _baffles


@pytest.fixture(scope="module")
def baffles() -> list[optika.baffles.Baffle]:
    """Load the design of the baffles, cut from a coarse grid of rays."""
    return esis.flights.f2.optics.baffles(
        samples_field_stop=11,
        samples_pupil_stop=11,
    )


def _openings(baffle: optika.baffles.Baffle) -> shapely.Geometry:
    """
    Compute the openings of a baffle as one shape, in millimeters.

    Parameters
    ----------
    baffle
        The baffle to find the openings of.
    """
    vertices = baffle.cutouts.vertices.explicit
    vertices = vertices.broadcast_to(na.shape(vertices))
    polygons = []
    for index in na.ndindex(na.shape(vertices), axis_ignored="vertex"):
        x = vertices.x[index].ndarray.to_value(u.mm)
        y = vertices.y[index].ndarray.to_value(u.mm)
        polygons.append(shapely.Polygon(np.stack([x, y], axis=~0)))
    return shapely.union_all(polygons)


def test_baffles_position(baffles: list[optika.baffles.Baffle]) -> None:
    system = esis.flights.f2.optics.design().system
    field_stop = next(s for s in system.surfaces_all if s.name == "field stop")
    z_field_stop = field_stop.transformation(na.Cartesian3dVectorArray() * u.mm).z

    assert len(baffles) == len(_baffles.position_baffles)
    for baffle, position in zip(baffles, _baffles.position_baffles):
        z = baffle.transformation(na.Cartesian3dVectorArray() * u.mm).z
        assert np.allclose(z - z_field_stop, position)


def test_baffles_openings(baffles: list[optika.baffles.Baffle]) -> None:
    for baffle in baffles:
        assert isinstance(baffle.cutouts, optika.apertures.PolygonalAperture)
        assert baffle.cutouts.vertices.z.unit.is_equivalent(u.mm)
        assert _openings(baffle).area > 0


def test_baffles_clear_of_the_beam(baffles: list[optika.baffles.Baffle]) -> None:
    system = esis.flights.f2.optics.design().system
    for baffle in baffles:
        openings = _openings(baffle)
        section = system.beam_section(
            baffle.transformation,
            samples_field_stop=5,
            samples_pupil_stop=5,
        )
        vertices = section.vertices.explicit
        vertices = vertices.broadcast_to(na.shape(vertices))
        x = vertices.x.ndarray.to_value(u.mm)
        y = vertices.y.ndarray.to_value(u.mm)
        where = np.isfinite(x) & np.isfinite(y)
        assert where.any()
        distance = shapely.distance(
            openings.boundary,
            shapely.points(x[where], y[where]),
        )
        assert shapely.contains_xy(openings, x[where], y[where]).all()
        assert distance.min() >= 0.9
