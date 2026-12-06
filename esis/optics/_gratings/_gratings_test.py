import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
import optika
import optika._tests.test_mixins
import esis
from ..mixins import _mixins_test


class AbstractTestAbstractGrating(
    optika._tests.test_mixins.AbstractTestPrintable,
    optika._tests.test_mixins.AbstractTestReplaceable,
    optika._tests.test_mixins.AbstractTestRollable,
    optika._tests.test_mixins.AbstractTestYawable,
    optika._tests.test_mixins.AbstractTestPitchable,
    optika._tests.test_mixins.AbstractTestTranslatable,
    _mixins_test.AbstractTestCylindricallyTransformable,
):
    def test_serial_number(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.serial_number, str)

    def test_manufacturing_number(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.manufacturing_number, str)

    def test_angle_input(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.angle_input
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)

    def test_angle_output(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.angle_output
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)

    def test_sag(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.sag, optika.sags.AbstractSag)

    def test_material(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.material, optika.materials.AbstractMaterial)

    def test_rulings(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.rulings, optika.rulings.AbstractRulings)

    def test_slope_error(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.slope_error
        if result is not None:
            assert isinstance(na.as_named_array(result), na.AbstractScalar)
            assert na.unit_normalized(result).is_equivalent(u.urad)

    def test_roughness(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.roughness
        if result is not None:
            assert isinstance(na.as_named_array(result), na.AbstractScalar)
            assert na.unit_normalized(result).is_equivalent(u.nm)

    def test_microroughness(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.microroughness
        if result is not None:
            assert isinstance(na.as_named_array(result), na.AbstractScalar)
            assert na.unit_normalized(result).is_equivalent(u.nm)

    def test_angle_aperture(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.angle_aperture
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.deg)

    def test_halfwidth_inner(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.halfwidth_inner
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_halfwidth_outer(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.halfwidth_outer
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_border(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.width_border
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_border_inner(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.width_border_inner
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_edge_inner(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.width_edge_inner
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_edge_outer(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.width_edge_outer
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_distance_edge_inner(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.distance_edge_inner
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_distance_edge_outer(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.distance_edge_outer
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_distance_apex(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.distance_apex
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_vertices(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        result = a.vertices
        if result is not None:
            assert isinstance(result, na.AbstractCartesian2dVectorArray)
            assert "vertex" in result.shape
            assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_shape(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        assert "vertex" not in a.shape

    def test_surface(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.surface, optika.surfaces.AbstractSurface)

    def test_surface_edges(
        self,
        a: esis.optics.abc.AbstractGrating,
    ) -> None:
        """
        Check the outlines of the substrate and of the clear aperture.

        The substrate has the edges it is given, and the clear aperture is the
        borders inside it, unless its vertices were measured.
        """
        surface = a.surface
        mech = surface.aperture_mechanical
        clear = surface.aperture
        mech = mech.transformation(mech.vertices)

        assert np.allclose(mech.x.min(), -a.distance_edge_inner)
        assert np.allclose(mech.x.max(), a.distance_edge_outer)
        assert np.allclose(2 * abs(mech.y).min(), a.width_edge_inner)
        assert np.allclose(2 * abs(mech.y).max(), a.width_edge_outer)

        if a.vertices is not None:
            assert clear.transformation is None
            assert np.all(clear.vertices.x == a.vertices.x)
            assert np.all(clear.vertices.y == a.vertices.y)
            assert np.all(clear.vertices.z == 0 * u.mm)
            return

        clear = clear.transformation(clear.vertices)

        assert np.allclose(clear.x.min(), -a.halfwidth_inner)
        assert np.allclose(clear.x.max(), a.halfwidth_outer)

        # every corner of the clear aperture is `width_border` from the nearer
        # side of the substrate
        angle = a.angle_aperture / 2
        x = clear.x + a.distance_apex
        distance_side = x * np.sin(angle) - abs(clear.y) * np.cos(angle)
        assert np.allclose(distance_side, a.width_border)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        esis.optics.Grating(
            serial_number="1234",
            manufacturing_number="ABCD",
            sag=optika.sags.SphericalSag(500 * u.mm),
            material=optika.materials.Mirror(),
            rulings=optika.rulings.SawtoothRulings(
                spacing=5000 / u.mm,
                depth=10 * u.nm,
                diffraction_order=1,
            ),
            width_edge_inner=5 * u.mm,
            width_edge_outer=25 * u.mm,
            distance_edge_inner=12 * u.mm,
            distance_edge_outer=16 * u.mm,
            width_border=1 * u.mm,
            width_border_inner=2 * u.mm,
            distance_radial=50 * u.mm,
            yaw=20 * u.deg,
            slope_error=3 * u.urad,
            roughness=4 * u.nm,
            microroughness=1 * u.nm,
        ),
        esis.optics.Grating(
            sag=optika.sags.SphericalSag(-924 * u.mm),
            material=optika.materials.Mirror(),
            rulings=optika.rulings.SawtoothRulings(
                spacing=1800 / u.mm,
                depth=10 * u.nm,
                diffraction_order=-1,
            ),
            width_edge_inner=3.70 * u.mm,
            width_edge_outer=23.34 * u.mm,
            distance_edge_inner=13.02 * u.mm,
            distance_edge_outer=10.49 * u.mm,
            width_border=2 * u.mm,
            width_border_inner=4.58 * u.mm,
            distance_radial=20.75 * u.mm,
        ),
        esis.optics.Grating(
            sag=optika.sags.SphericalSag(-924 * u.mm),
            material=optika.materials.Mirror(),
            rulings=optika.rulings.SawtoothRulings(
                spacing=1800 / u.mm,
                depth=10 * u.nm,
                diffraction_order=-1,
            ),
            width_edge_inner=3.70 * u.mm,
            width_edge_outer=23.34 * u.mm,
            distance_edge_inner=13.02 * u.mm,
            distance_edge_outer=10.49 * u.mm,
            width_border=2 * u.mm,
            width_border_inner=4.58 * u.mm,
            vertices=na.Cartesian2dVectorArray(
                x=na.ScalarArray([-8.43, 8.57, 8.32, -8.44] * u.mm, axes="vertex"),
                y=na.ScalarArray([1.71, 8.27, -8.56, -1.61] * u.mm, axes="vertex"),
            ),
            distance_radial=20.75 * u.mm,
        ),
    ],
)
class TestGrating(
    AbstractTestAbstractGrating,
):
    pass


def test_shape_vertices() -> None:
    """The vertices of each grating add its axes, but not the ``vertex`` axis."""
    shape = dict(channel=2, vertex=4)
    a = esis.optics.Grating(
        distance_radial=na.ScalarArray([20, 21] * u.mm, axes="channel"),
        vertices=na.Cartesian2dVectorArray(
            x=na.ScalarArray.zeros(shape) * u.mm,
            y=na.ScalarArray.zeros(shape) * u.mm,
        ),
        roll=na.ScalarArray([0, 1, 2] * u.deg, axes="time"),
    )
    assert a.shape == dict(channel=2, time=3)
