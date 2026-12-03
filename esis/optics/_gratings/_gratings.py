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
    def num_folds(self) -> int:
        """
        The order of the rotational symmetry of the optical system.

        This determines the aperture wedge angle of this grating.
        """

    @property
    def angle_aperture(self) -> u.Quantity | na.AbstractScalar:
        r"""
        The angle of the grating's aperture.

        If :attr:`width_edge_inner` and :attr:`width_edge_outer` are given,
        this is the angle between the sides of the substrate they imply.
        Otherwise, this is equal to :math:`2 \pi / n` radians, where :math:`n`
        is the order of the rotational symmetry of the optical system.
        """
        width_edge_inner = self.width_edge_inner
        width_edge_outer = self.width_edge_outer
        if width_edge_inner is None or width_edge_outer is None:
            return (360 * u.deg) / self.num_folds
        height = self.height_mechanical
        slope = (width_edge_outer - width_edge_inner) / (2 * height)
        return (2 * np.arctan(slope)).to(u.deg)

    @property
    def height_mechanical(self) -> u.Quantity | na.AbstractScalar:
        """
        The length of the substrate from its narrow edge to its wide edge.

        This is the sum of the clear aperture's extent on either side of the
        vertex and the borders on the narrow and wide edges.
        """
        return (
            self.width_border_inner
            + self.halfwidth_inner
            + self.halfwidth_outer
            + self.width_border
        )

    @property
    def distance_apex(self) -> u.Quantity | na.AbstractScalar:
        """
        The distance from the vertex to the apex of the sides of the substrate.

        The two sides of the substrate, extended past its narrow edge, meet at
        this point, which lies on the inner side of the vertex.
        If :attr:`width_edge_inner` and :attr:`width_edge_outer` are given,
        it is where those widths place it.
        Otherwise, the sides are each :attr:`clearance` from a plane through
        the axis of symmetry at the edge of this channel's wedge.
        """
        angle = self.angle_aperture / 2
        width_edge_inner = self.width_edge_inner
        if width_edge_inner is None or self.width_edge_outer is None:
            return self.distance_radial - self.clearance / np.sin(angle)
        return (
            self.width_border_inner
            + self.halfwidth_inner
            + width_edge_inner / 2 / np.tan(angle)
        )

    @property
    @abc.abstractmethod
    def halfwidth_inner(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the apex to the inner edge of the clear aperture."""

    @property
    @abc.abstractmethod
    def halfwidth_outer(self) -> u.Quantity | na.AbstractScalar:
        """The distance from the apex to the outer edge of the clear aperture."""

    @property
    @abc.abstractmethod
    def width_border(self) -> u.Quantity | na.AbstractScalar:
        """The nominal width of the border around the clear aperture."""

    @property
    @abc.abstractmethod
    def width_border_inner(self) -> u.Quantity | na.AbstractScalar:
        """The width of the border on the narrow edge of the grating."""

    @property
    @abc.abstractmethod
    def clearance(self) -> u.Quantity | na.AbstractScalar:
        """
        The minimum distance between adjacent physical gratings.

        This sets the sides of the substrate only if :attr:`width_edge_inner`
        or :attr:`width_edge_outer` is not given.
        """

    @property
    @abc.abstractmethod
    def width_edge_inner(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The width of the substrate along its narrow edge.

        If this and :attr:`width_edge_outer` are given, they set the sides of
        the substrate, as a drawing of it does.
        Otherwise, the sides are set by :attr:`num_folds` and
        :attr:`clearance`.
        """

    @property
    @abc.abstractmethod
    def width_edge_outer(self) -> None | u.Quantity | na.AbstractScalar:
        """
        The width of the substrate along its wide edge.

        See :attr:`width_edge_inner`.
        """

    @property
    def transformation(self) -> na.transformations.AbstractTransformation:
        rotation = na.transformations.Cartesian3dRotationX(180 * u.deg)
        return super().transformation @ rotation

    @property
    def surface(self) -> optika.surfaces.Surface:
        """Represent this object as an :mod:`optika` surface."""
        angle_aperture = self.angle_aperture
        halfwidth_inner = self.halfwidth_inner
        halfwidth_outer = self.halfwidth_outer
        width_border = self.width_border
        width_border_inner = self.width_border_inner
        # The sides of the clear aperture are parallel to those of the
        # substrate and `width_border` inside them, so its apex is that much
        # further out along the bisector.
        offset_mechanical = self.distance_apex
        offset_clear = offset_mechanical - width_border / np.sin(angle_aperture / 2)
        return optika.surfaces.Surface(
            name="grating",
            sag=self.sag,
            material=self.material,
            aperture=optika.apertures.IsoscelesTrapezoidalAperture(
                x_left=offset_clear - halfwidth_inner,
                x_right=offset_clear + halfwidth_outer,
                angle=angle_aperture,
                transformation=na.transformations.Cartesian3dTranslation(
                    x=-offset_clear,
                ),
            ),
            aperture_mechanical=optika.apertures.IsoscelesTrapezoidalAperture(
                x_left=offset_mechanical - (halfwidth_inner + width_border_inner),
                x_right=offset_mechanical + halfwidth_outer + width_border,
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

    num_folds: int = 0
    """
    The order of the rotational symmetry of the optical system.
    
    This determines the aperture wedge angle of this grating.
    """

    halfwidth_inner: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance from the apex to the inner edge of the clear aperture."""

    halfwidth_outer: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The distance from the apex to the outer edge of the clear aperture."""

    width_border: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The nominal width of the border around the clear aperture."""

    width_border_inner: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The width of the border on the narrow edge of the grating."""

    clearance: u.Quantity | na.AbstractScalar = 0 * u.mm
    """The minimum distance between adjacent physical gratings."""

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

    width_edge_inner: None | u.Quantity | na.AbstractScalar = None
    """
    The width of the substrate along its narrow edge, or :obj:`None` to set
    the sides of the substrate from :attr:`num_folds` and :attr:`clearance`.
    """

    width_edge_outer: None | u.Quantity | na.AbstractScalar = None
    """
    The width of the substrate along its wide edge, or :obj:`None` to set
    the sides of the substrate from :attr:`num_folds` and :attr:`clearance`.
    """
