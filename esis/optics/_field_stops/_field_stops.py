import abc
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import optika

__all__ = [
    "FieldStop",
]


@dataclasses.dataclass(eq=False, repr=False)
class AbstractFieldStop(
    optika.mixins.Printable,
    optika.mixins.Replaceable,
    optika.mixins.Rollable,
    optika.mixins.Translatable,
):
    """An interface describing the field stop of the instrument."""

    @property
    @abc.abstractmethod
    def num_folds(self) -> int:
        """The order of the rotational symmetry of the optical system."""

    @property
    def num_sides(self) -> int:
        """The number of sides of the field stop's aperture."""
        return self.num_folds

    @property
    @abc.abstractmethod
    def radius_clear(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the center to a vertex of the clear aperture."""

    @property
    def width_clear(self) -> u.Quantity:
        """The width of the clear aperture from edge to edge."""
        return 2 * self.radius_clear * np.cos(360 * u.deg / self.num_sides / 2)

    @property
    @abc.abstractmethod
    def radius_mechanical(self) -> u.Quantity | na.AbstractScalar:
        """The radius of the exterior edge of the field stop."""

    @property
    @abc.abstractmethod
    def vertices(self) -> None | na.AbstractCartesian2dVectorArray:
        """
        The measured vertices of the clear aperture, in local coordinates.

        If :obj:`None`, the clear aperture is the regular polygon with
        :attr:`num_sides` sides and a vertex at :attr:`radius_clear` on the
        :math:`x` axis.
        """

    @property
    def shape(self) -> dict[str, int]:
        """
        The broadcasted shape of the fields of this field stop.

        The ``vertex`` axis of :attr:`vertices` runs around the clear aperture
        rather than across field stops, so it is left out.
        """
        shapes = [
            na.shape(getattr(self, field.name))
            for field in dataclasses.fields(self)
            if field.name != "vertices"
        ]
        shape_vertices = na.shape(self.vertices)
        shape_vertices = {a: shape_vertices[a] for a in shape_vertices if a != "vertex"}
        return na.broadcast_shapes(*shapes, shape_vertices)

    @property
    def aperture(self) -> optika.apertures.AbstractPolygonalAperture:
        """The clear aperture, regular or as measured."""
        vertices = self.vertices
        if vertices is None:
            return optika.apertures.RegularPolygonalAperture(
                radius=self.radius_clear,
                num_vertices=self.num_sides,
            )
        return optika.apertures.PolygonalAperture(
            vertices=na.Cartesian3dVectorArray(
                x=vertices.x,
                y=vertices.y,
                z=0 * na.unit(vertices.x),
            ),
        )

    @property
    def surface(self) -> optika.surfaces.Surface:
        """Represent this object as an :mod:`optika` surface."""
        return optika.surfaces.Surface(
            name="field stop",
            aperture=self.aperture,
            aperture_mechanical=optika.apertures.CircularAperture(
                radius=self.radius_mechanical,
            ),
            is_field_stop=True,
            transformation=self.transformation,
        )


@dataclasses.dataclass(eq=False, repr=False)
class FieldStop(
    AbstractFieldStop,
):
    """
    A model of the field stop of the instrument.

    This element restricts the field of view of the spectrograph to simplify
    the inversion process.
    """

    num_folds: int = 0
    """The order of the rotational symmetry of the optical system."""

    radius_clear: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance from the center to a vertex of the clear aperture."""

    radius_mechanical: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The radius of the exterior edge of the field stop."""

    vertices: None | na.AbstractCartesian2dVectorArray = None
    """
    The measured vertices of the clear aperture, in local coordinates, along
    the ``vertex`` axis.

    If :obj:`None`, the clear aperture is the regular polygon with
    :attr:`num_sides` sides and a vertex at :attr:`radius_clear` on the
    :math:`x` axis.
    """

    translation: u.Quantity | na.AbstractCartesian3dVectorArray = 0 * u.mm
    """A transformation which can arbitrarily translate this object."""

    roll: u.Quantity | na.AbstractScalar = 0 * u.deg
    """The roll angle of this object"""
