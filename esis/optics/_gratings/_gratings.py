import abc
import dataclasses
import numpy as np
import astropy.units as u
import named_arrays as na
import optika.mixins
from .. import mixins

__all__ = [
    "AbstractGrating",
    "Grating",
]


@dataclasses.dataclass(eq=False, repr=False)
class AbstractGrating(
    optika.mixins.Printable,
    optika.mixins.Replaceable,
    optika.mixins.Rollable,
    optika.mixins.Yawable,
    optika.mixins.Pitchable,
    optika.mixins.Translatable,
    mixins.CylindricallyTransformable,
):
    """An interface describing the diffraction gratings of the instrument."""

    @property
    @abc.abstractmethod
    def serial_number(self) -> str:
        """The serial number of this diffraction grating."""

    @property
    @abc.abstractmethod
    def manufacturing_number(self) -> str:
        """An additional number describing this diffraction grating."""

    @property
    @abc.abstractmethod
    def angle_input(self) -> u.Quantity | na.AbstractScalar:
        """The nominal angle of the incident light from the field stop."""

    @property
    @abc.abstractmethod
    def angle_output(self) -> u.Quantity | na.AbstractScalar:
        """The nominal angle of reflected light to the detectors."""

    @property
    @abc.abstractmethod
    def sag(self) -> None | optika.sags.AbstractSag:
        """The sag function of this grating."""

    @property
    @abc.abstractmethod
    def material(self) -> None | optika.materials.AbstractMaterial:
        """The optical material composing this grating."""

    @property
    @abc.abstractmethod
    def rulings(self) -> None | optika.rulings.AbstractRulings:
        """The ruling pattern of this grating."""

    @property
    @abc.abstractmethod
    def slope_error(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The RMS slope error of the figure of this grating.

        It is measured with the step and kernel sizes of the
        ``parameters_slope_error`` of :attr:`sag`. In a design, this is the
        specification of the grating, and in a model of the grating as built,
        its measurement.
        """

    @property
    @abc.abstractmethod
    def roughness(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The RMS roughness of this grating.

        It is measured over the periods of the ``parameters_roughness`` of
        :attr:`sag`. In a design, this is the specification of the grating, and
        in a model of the grating as built, its measurement.
        """

    @property
    @abc.abstractmethod
    def microroughness(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The RMS microroughness of this grating.

        It is measured over the periods of the ``parameters_microroughness`` of
        :attr:`sag`. In a design, this is the specification of the grating, and
        in a model of the grating as built, its measurement.
        """

    @property
    @abc.abstractmethod
    def width_edge_inner(self) -> u.Quantity | na.AbstractScalar:
        """The width of the narrow edge of the substrate."""

    @property
    @abc.abstractmethod
    def width_edge_outer(self) -> u.Quantity | na.AbstractScalar:
        """The width of the wide edge of the substrate."""

    @property
    @abc.abstractmethod
    def distance_edge_inner(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the vertex to the narrow edge of the substrate."""

    @property
    @abc.abstractmethod
    def distance_edge_outer(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the vertex to the wide edge of the substrate."""

    @property
    @abc.abstractmethod
    def width_border(self) -> u.Quantity | na.AbstractScalar:
        """
        The width of the border on the sides and wide edge of the substrate.

        The clear aperture is this far inside them.
        """

    @property
    @abc.abstractmethod
    def width_border_inner(self) -> u.Quantity | na.AbstractScalar:
        """
        The width of the border on the narrow edge of the substrate.

        The clear aperture is this far inside it.
        """

    @property
    @abc.abstractmethod
    def vertices(self) -> None | na.AbstractCartesian2dVectorArray:
        """
        The measured vertices of the clear aperture, in the coordinates of the surface.

        If :obj:`None`, the clear aperture is :attr:`width_border` inside the
        sides and the wide edge of the substrate, and
        :attr:`width_border_inner` inside its narrow edge.
        """

    @property
    def shape(self) -> dict[str, int]:
        """
        The broadcasted shape of the fields of this grating.

        The ``vertex`` axis of :attr:`vertices` runs around the clear aperture
        of one grating rather than across the gratings, so it is left out.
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
    def halfwidth_inner(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the vertex to the narrow edge of the clear aperture."""
        return self.distance_edge_inner - self.width_border_inner

    @property
    def halfwidth_outer(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the vertex to the wide edge of the clear aperture."""
        return self.distance_edge_outer - self.width_border

    @property
    def angle_aperture(self) -> u.Quantity | na.AbstractScalar:
        """
        The angle between the sides of the substrate.

        The sides of the clear aperture are parallel to them.
        """
        height = self.distance_edge_inner + self.distance_edge_outer
        width = self.width_edge_outer - self.width_edge_inner
        return (2 * np.arctan(width / (2 * height))).to(u.deg)

    @property
    def distance_apex(self) -> u.Quantity | na.AbstractScalar:
        """
        The distance from the vertex to the apex of the substrate.

        The apex is where the sides of the substrate meet when extended past
        its narrow edge.
        """
        angle = self.angle_aperture / 2
        return self.distance_edge_inner + self.width_edge_inner / 2 / np.tan(angle)

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        rotation = na.transformations.Cartesian3dRotationX(180 * u.deg)
        return super().transformation @ rotation

    @property
    def surface(self) -> optika.surfaces.Surface:
        """Represent this object as an :mod:`optika` surface."""
        angle_aperture = self.angle_aperture
        # The sides of the clear aperture are parallel to those of the
        # substrate and `width_border` inside them, so its apex is
        # `width_border / sin(angle_aperture / 2)` further out along the
        # bisector.
        offset_mechanical = self.distance_apex
        offset_clear = offset_mechanical - self.width_border / np.sin(
            angle_aperture / 2
        )
        vertices = self.vertices
        if vertices is None:
            aperture = optika.apertures.IsoscelesTrapezoidalAperture(
                x_left=offset_clear - self.halfwidth_inner,
                x_right=offset_clear + self.halfwidth_outer,
                angle=angle_aperture,
                transformation=na.transformations.Cartesian3dTranslation(
                    x=-offset_clear,
                ),
            )
        else:
            aperture = optika.apertures.PolygonalAperture(
                vertices=na.Cartesian3dVectorArray(
                    x=vertices.x,
                    y=vertices.y,
                    z=0 * na.unit(vertices.x),
                ),
            )
        return optika.surfaces.Surface(
            name="grating",
            sag=self.sag,
            material=self.material,
            aperture=aperture,
            aperture_mechanical=optika.apertures.IsoscelesTrapezoidalAperture(
                x_left=offset_mechanical - self.distance_edge_inner,
                x_right=offset_mechanical + self.distance_edge_outer,
                angle=angle_aperture,
                transformation=na.transformations.Cartesian3dTranslation(
                    x=-offset_mechanical,
                ),
            ),
            rulings=self.rulings,
            is_pupil_stop=True,
            transformation=self.transformation,
        )


@dataclasses.dataclass(eq=False, repr=False)
class Grating(
    AbstractGrating,
):
    """A model of the diffraction gratings of this instrument."""

    serial_number: str = ""
    """The serial number of this diffraction grating."""

    manufacturing_number: str = ""
    """An additional number describing this diffraction grating."""

    angle_input: u.Quantity = 0 * u.deg
    """The nominal angle of the incident light from the field stop."""

    angle_output: u.Quantity = 0 * u.deg
    """The nominal angle of reflected light to the detectors."""

    sag: None | optika.sags.AbstractSag = None
    """The sag function of this grating."""

    material: None | optika.materials.AbstractMaterial = None
    """The optical material composing this grating."""

    rulings: None | optika.rulings.AbstractRulings = None
    """The ruling pattern of this grating."""

    width_edge_inner: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The width of the narrow edge of the substrate."""

    width_edge_outer: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The width of the wide edge of the substrate."""

    distance_edge_inner: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance from the vertex to the narrow edge of the substrate."""

    distance_edge_outer: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance from the vertex to the wide edge of the substrate."""

    width_border: u.Quantity | na.AbstractScalar = 0 * u.mm
    """
    The width of the border on the sides and wide edge of the substrate.

    The clear aperture is this far inside them.
    """

    width_border_inner: u.Quantity | na.AbstractScalar = 0 * u.mm
    """
    The width of the border on the narrow edge of the substrate.

    The clear aperture is this far inside it.
    """

    vertices: None | na.AbstractCartesian2dVectorArray = None
    """
    The measured vertices of the clear aperture, in the coordinates of the
    surface, along the ``vertex`` axis.

    If :obj:`None`, the clear aperture is :attr:`width_border` inside the
    sides and the wide edge of the substrate, and :attr:`width_border_inner`
    inside its narrow edge.
    """

    distance_radial: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance of this object from the axis of symmetry."""

    azimuth: u.Quantity | na.AbstractScalar = 0 * u.deg
    """The angle of rotation about the axis of symmetry."""

    translation: u.Quantity | na.AbstractCartesian3dVectorArray = 0 * u.mm
    """A transformation which can arbitrarily translate this object."""

    pitch: u.Quantity | na.AbstractScalar = 0 * u.deg
    """The pitch angle of this object."""

    yaw: u.Quantity | na.AbstractScalar = 0 * u.deg
    """The yaw angle of this object."""

    roll: u.Quantity | na.AbstractScalar = 0 * u.deg
    """The roll angle of this object"""

    slope_error: None | u.Quantity | na.AbstractScalar = None
    """
    The RMS slope error of the figure of this grating, with the step and
    kernel sizes of the ``parameters_slope_error`` of :attr:`sag`.
    """

    roughness: None | u.Quantity | na.AbstractScalar = None
    """
    The RMS roughness of this grating, over the periods of the
    ``parameters_roughness`` of :attr:`sag`.
    """

    microroughness: None | u.Quantity | na.AbstractScalar = None
    """
    The RMS microroughness of this grating, over the periods of the
    ``parameters_microroughness`` of :attr:`sag`.
    """
