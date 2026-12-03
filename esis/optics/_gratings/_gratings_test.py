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

    def test_num_folds(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.num_folds, int)
        assert a.num_folds >= 0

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

    def test_clearance(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.clearance
        assert isinstance(na.as_named_array(result), na.AbstractScalar)
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_edge_inner(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.width_edge_inner
        if result is not None:
            assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_width_edge_outer(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.width_edge_outer
        if result is not None:
            assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_height_mechanical(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.height_mechanical
        assert na.unit_normalized(result).is_equivalent(u.mm)
        assert np.all(result > 0 * u.mm)

    def test_distance_apex(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        result = a.distance_apex
        assert na.unit_normalized(result).is_equivalent(u.mm)

    def test_surface(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        assert isinstance(a.surface, optika.surfaces.AbstractSurface)

    def test_surface_edges(
        self,
        a: esis.optics.abc.AbstractGrating,
    ):
        """
        Check the substrate against the clear aperture and its edge widths.

        The substrate spans the borders around the clear aperture, and if its
        edge widths are given, the substrate has them.
        """
        surface = a.surface
        clear = surface.aperture
        mech = surface.aperture_mechanical
        clear = na.nominal(clear.transformation(clear.vertices))
        mech = na.nominal(mech.transformation(mech.vertices))

        assert np.allclose(mech.x.max(), clear.x.max() + a.width_border)
        assert np.allclose(mech.x.min(), clear.x.min() - a.width_border_inner)

        # the sides of the clear aperture are `width_border` inside the sides
        # of the substrate
        angle = a.angle_aperture / 2
        x = clear.x.max()
        y_mech = (x + a.distance_apex) * np.tan(angle)
        y_clear = y_mech - a.width_border / np.cos(angle)
        assert np.allclose(clear.y.max(), y_clear)

        if a.width_edge_inner is not None and a.width_edge_outer is not None:
            width = 2 * mech.y.max()
            assert np.allclose(width, a.width_edge_outer)
            # the narrow corners are the vertices nearest the apex
            r = np.sqrt(np.square(mech.x + a.distance_apex) + np.square(mech.y))
            width_inner = 2 * r.min() * np.sin(angle)
            assert np.allclose(width_inner, a.width_edge_inner)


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
            num_folds=8,
            halfwidth_inner=10 * u.mm,
            halfwidth_outer=15 * u.mm,
            width_border=1 * u.mm,
            width_border_inner=2 * u.mm,
            clearance=1 * u.mm,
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
            num_folds=8,
            halfwidth_inner=8.44 * u.mm,
            halfwidth_outer=8.49 * u.mm,
            width_border=2 * u.mm,
            width_border_inner=4.58 * u.mm,
            clearance=1.25 * u.mm,
            distance_radial=20.75 * u.mm,
            width_edge_inner=3.70 * u.mm,
            width_edge_outer=23.34 * u.mm,
        ),
    ],
)
class TestGrating(
    AbstractTestAbstractGrating,
):
    pass
