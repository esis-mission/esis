import collections.abc
import copy
import dataclasses
import pathlib
import pytest
import numpy as np
import astropy.units as u
import astropy.table
import named_arrays as na
import optika
import esis


def _uncertain(
    a: object,
    path: str = "",
    seen: None | set[int] = None,
) -> dict[str, na.AbstractUncertainScalarArray]:
    """Every uncertain array in a (possibly nested) object, by its path."""
    if seen is None:
        seen = set()
    if id(a) in seen:
        return dict()
    seen.add(id(a))
    if isinstance(a, na.AbstractUncertainScalarArray):
        return {path: a}
    if isinstance(a, dict):
        items = a.items()
    elif isinstance(a, (list, tuple)):
        items = enumerate(a)
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        items = ((f.name, getattr(a, f.name)) for f in dataclasses.fields(a))
    else:
        return dict()
    result = dict()
    for key, value in items:
        result |= _uncertain(value, f"{path}.{key}".lstrip("."), seen)
    return result


def _is_uncertain(a: object) -> bool:
    """Whether any part of a (possibly nested) object is an uncertain array."""
    return len(_uncertain(a)) > 0


_derived = {"grating.rulings.efficiency_measured.outputs"}
"""
The paths of the uncertain arrays which are derived from the parameters
rather than drawn.

The efficiency of the measured rulings is the measurement divided by the
coating on the effective rays, which depend on the spacing of the rulings.
"""


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_full(num_distribution: int):
    result = esis.flights.f1.optics.design_full(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert _is_uncertain(result) == (num_distribution != 0)


def test_design_full_grating_outline() -> None:
    """
    Check the outline of the gratings against the grating drawing.

    The corners of the substrate are 13.02 mm from the vertex on the narrow
    edge, 1.85 mm either side of the center line, and 10.49 mm from the vertex
    on the wide edge, 11.67 mm either side of it. The clear aperture is 4.58 mm
    inside the narrow edge and 2 mm inside the others.
    """
    grating = esis.flights.f1.optics.design_full(num_distribution=0).grating
    surface = grating.surface
    mech = surface.aperture_mechanical
    mech = mech.transformation(mech.vertices)
    clear = surface.aperture
    clear = clear.transformation(clear.vertices)
    assert np.allclose(mech.x.min(), -13.02 * u.mm)
    assert np.allclose(mech.x.max(), 10.49 * u.mm)
    assert np.allclose(abs(mech.y).min(), 1.85 * u.mm)
    assert np.allclose(abs(mech.y).max(), 11.67 * u.mm)
    assert np.allclose(clear.x.min(), (-13.02 + 4.58) * u.mm)
    assert np.allclose(clear.x.max(), (10.49 - 2) * u.mm)


def test_design_full_grating_clearance() -> None:
    """
    Check that the substrates of neighboring gratings do not touch.

    Every corner of a substrate is more than 1 mm from the plane between its
    channel and the next, so neighboring substrates are more than 2 mm apart.
    """
    result = esis.flights.f1.optics.design_full(num_distribution=0)
    grating = result.grating
    aperture = grating.surface.aperture_mechanical
    corners = aperture.transformation(aperture.vertices)
    # the corners relative to the axis of symmetry, in the plane of the grating
    x = grating.distance_radial + corners.x
    y = abs(corners.y)
    angle = 180 * u.deg / result.primary_mirror.num_folds
    distance = x * np.sin(angle) - y * np.cos(angle)
    assert np.all(distance > 1 * u.mm)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design(num_distribution: int):
    result = esis.flights.f1.optics.design(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert _is_uncertain(result) == (num_distribution != 0)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_design_single(num_distribution: int):
    result = esis.flights.f1.optics.design_single(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert _is_uncertain(result) == (num_distribution != 0)


@pytest.mark.parametrize(
    argnames="function",
    argvalues=[
        esis.flights.f1.optics.design_full,
        esis.flights.f1.optics.design,
        esis.flights.f1.optics.design_single,
        esis.flights.f1.optics.as_built_unfocused,
    ],
)
def test_seed(
    function: collections.abc.Callable[..., esis.optics.Instrument],
) -> None:
    """The same seed draws the same samples, and another seed draws others."""
    result = _uncertain(function(num_distribution=11, seed=0))
    again = _uncertain(function(num_distribution=11, seed=0))
    other = _uncertain(function(num_distribution=11, seed=1))

    assert result
    assert again.keys() == result.keys()
    assert other.keys() == result.keys()

    for path in result:
        assert np.all(again[path] == result[path]), path
        # a derived array needn't vary with the samples it is derived from
        if path not in _derived:
            assert np.all(other[path].distribution != result[path].distribution), path


@pytest.mark.parametrize(
    argnames="function",
    argvalues=[
        esis.flights.f1.optics.design_full,
        esis.flights.f1.optics.as_built_unfocused,
    ],
)
def test_seed_independent(
    function: collections.abc.Callable[..., esis.optics.Instrument],
) -> None:
    """
    Check that the samples of each parameter are independent of the others.

    Each parameter is drawn with a seed of its own, since two drawn with the
    same seed would have the same samples, except where the model ties one
    parameter to another: the field stop moves with the primary mirror.
    """
    uncertain = _uncertain(function(num_distribution=11, seed=0))

    # the samples of each parameter, scaled to span -1 to 1
    normalized = dict()
    for path, a in uncertain.items():
        if path in _derived:
            continue
        assert isinstance(a, na.UniformUncertainScalarArray), path
        normalized[path] = (a.distribution - a.nominal) / a.width

    tied = [
        {"primary_mirror.translation.x", "field_stop.translation.x"},
        {"primary_mirror.translation.y", "field_stop.translation.y"},
    ]

    # each pair of parameters, once
    items = list(normalized.items())
    for i, (path_1, a_1) in enumerate(items):
        for path_2, a_2 in items[:i]:
            if {path_1, path_2} in tied:
                assert np.all(a_1 == a_2), (path_1, path_2)
            else:
                assert not np.all(np.isclose(a_1, a_2)), (path_1, path_2)


@pytest.mark.parametrize(
    argnames="function",
    argvalues=[
        esis.flights.f1.optics._as_built_focused,
        esis.flights.f1.optics.as_built,
    ],
)
def test_seed_as_built(
    function: collections.abc.Callable[..., esis.optics.Instrument],
) -> None:
    """
    Check that the focused and aligned models keep the samples of the unfocused one.

    They are made from the samples which
    :func:`esis.flights.f1.optics.as_built_unfocused` draws with the same
    seed, so every uncertain parameter of that model is the same in them,
    except where the focus puts each grating along the optic axis.
    """
    result = _uncertain(function(num_distribution=2, seed=0))
    unfocused = _uncertain(
        esis.flights.f1.optics.as_built_unfocused(num_distribution=2, seed=0)
    )

    del unfocused["grating.translation.z"]

    for path in unfocused:
        assert np.all(result[path] == unfocused[path]), path


@pytest.mark.parametrize(
    argnames="function,method",
    argvalues=[
        (
            esis.flights.f1.optics._as_built_focused,
            esis.optics.abc.AbstractInstrument.focus_grating,
        ),
        (
            esis.flights.f1.optics.as_built,
            esis.optics.abc.AbstractInstrument.align_grating,
        ),
    ],
)
def test_as_built_sensor(
    function: collections.abc.Callable[..., esis.optics.Instrument],
    method: collections.abc.Callable[..., esis.optics.Instrument],
) -> None:
    """
    Check that the tolerance on the focus of the sensors is added after the focus.

    The gratings are focused and aligned on the sensors where the design
    puts them along the optic axis, rather than on each sample of where they
    might sit, but on where each sample puts them across it. The tolerance
    along the axis is still there afterward, in the raytrace as well as in
    the model.
    """
    result = function(num_distribution=2, seed=0)

    unfocused = esis.flights.f1.optics.as_built_unfocused(num_distribution=2, seed=0)
    camera = unfocused.camera
    sensor = camera.sensor
    translation = sensor.translation
    nominal = unfocused.replace(
        camera=camera.replace(
            sensor=sensor.replace(
                translation=translation.replace(z=na.nominal(translation.z)),
            ),
        ),
    )
    expected = method(nominal, wavelength=esis.flights.f1.spectrum.O_V.wavelength)

    grating = _uncertain(result.grating)
    grating_expected = _uncertain(expected.grating)
    assert grating.keys() == grating_expected.keys()
    for path in grating_expected:
        assert np.all(grating[path] == grating_expected[path]), path

    translation_result = _uncertain(result.camera.sensor.translation)
    translation_expected = _uncertain(translation)
    assert translation_result.keys() == translation_expected.keys() == {"x", "y", "z"}
    for path in translation_expected:
        assert np.all(translation_result[path] == translation_expected[path]), path

    # against a raytrace built from scratch, so that one cached while the
    # sensors were where the design puts them would show up as a difference
    surface = _uncertain(result.system.sensor)
    surface_expected = _uncertain(result.replace().system.sensor)
    assert surface.keys() == surface_expected.keys()
    for path in surface_expected:
        assert np.all(surface[path] == surface_expected[path]), path


def test_design_tolerance_sensor() -> None:
    """
    Check the tolerances on the placement of the sensors.

    They are placed to within a millimeter across the optic axis, and to
    within the error of their focus along it: half a millimeter from the
    experiment which found it, 50 microns from the shims, and 0.1 mm from
    their tip and tilt, added in quadrature.
    """
    nominal = esis.flights.f1.optics.design(num_distribution=0).camera.sensor
    sensor = esis.flights.f1.optics.design(num_distribution=11).camera.sensor
    translation = sensor.translation

    assert translation.x.nominal == nominal.translation.x
    assert translation.y.nominal == nominal.translation.y
    assert translation.z.nominal == nominal.translation.z

    assert translation.x.width == 1 * u.mm
    assert translation.y.width == 1 * u.mm
    assert np.isclose(translation.z.width, 512 * u.um, atol=1 * u.um)


def test_design_distance_grating() -> None:
    """
    Check the arms of the grating against the prescription.

    The design centers the field stop on the axis and places the grating and
    the sensor of a channel at the same azimuth, each at its own distance from
    the axis, so each arm is the hypotenuse of the distance along the axis and
    the distance across it.
    """
    design = esis.flights.f1.optics.design_single(num_distribution=0)
    field_stop = design.field_stop
    grating = design.grating
    sensor = design.camera.sensor

    expected_input = np.hypot(
        grating.translation.z - field_stop.translation.z,
        grating.distance_radial,
    )
    expected_output = np.hypot(
        sensor.translation.z - grating.translation.z,
        sensor.distance_radial - grating.distance_radial,
    )

    assert np.isclose(design.distance_grating_input, expected_input)
    assert np.isclose(design.distance_grating_output, expected_output)


def test_design_magnification() -> None:
    """
    Check the magnification against the image of the field stop.

    The field stop sits at the focus of the primary mirror, so every ray
    through a point on its edge lands at the same point of the detector, and
    the outline of the stop traced through the center of the pupil is the
    outline of its image. Across the dispersion, along the :math:`y` axis of
    the detector, the image is as tall as the stop is wide from edge to edge,
    times the magnification.
    """
    design = esis.flights.f1.optics.design_single(num_distribution=0)
    wavelength = esis.flights.f1.spectrum.O_V.wavelength
    system = design.system

    # The vertices of the outline are along an axis named the same as those
    # of every polygonal aperture they are traced through, which would
    # broadcast against each other, so it is renamed.
    outline = system.field_stop_polygon(wavelength).vertices.xy
    outline = outline.combine_axes(axes=("vertex",), axis_new="outline")

    rays = system.rayfunction(
        wavelength=wavelength,
        field=outline,
        pupil=na.Cartesian2dVectorArray(0, 0),
        normalized_field=False,
        efficiency=False,
    )
    y = rays.outputs.position.y
    height = y.max() - y.min()

    expected = design.magnification * design.field_stop.width_clear
    assert np.isclose(height, expected, rtol=0.005)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built_unfocused(num_distribution: int):
    result = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert _is_uncertain(result) == (num_distribution != 0)


def test_as_built_unfocused_camera() -> None:
    """
    Check the measured properties of each tap of each camera.

    The gain, read noise, and dark current were measured for each tap of each
    camera, and the read noise reaches the surface as one value for each
    camera.
    """
    camera = esis.flights.f1.optics.as_built_unfocused(num_distribution=0).camera
    shape = {"channel": 4, camera.axis_tap_y: 2, camera.axis_tap_x: 2}

    assert camera.gain.shape == shape
    assert camera.sensor.readout_noise.shape == shape
    assert camera.dark_current.shape == shape

    # the range the verification decks give for every tap of every camera
    assert camera.gain.min() == 2.50 * u.electron / u.DN
    assert camera.gain.max() == 2.63 * u.electron / u.DN

    assert camera.surface.read_noise.shape == {"channel": 4}


def test_design_focus_grating():
    """The design is already focused, so focusing it should move nothing."""
    design = esis.flights.f1.optics.design(num_distribution=0)
    result = design.focus_grating(
        wavelength=esis.flights.f1.spectrum.O_V.wavelength,
    )
    dz = result.grating.translation.z - design.grating.translation.z
    assert np.all(np.abs(dz) < 10 * u.um)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built_focused(num_distribution: int):
    result = esis.flights.f1.optics._as_built_focused(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)

    as_built = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution,
    )
    dz = na.nominal(result.grating.translation.z) - na.nominal(
        as_built.grating.translation.z
    )
    # the measured radii are shorter than the design radius, so every
    # grating moves toward the field stop by a fraction of a millimeter
    assert np.all(dz > 0.3 * u.mm)
    assert np.all(dz < 0.9 * u.mm)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_position_image(num_distribution: int):
    """The design puts the O V line where the sensor says it does."""
    design = esis.flights.f1.optics.design(num_distribution=num_distribution)

    position = design.position_line(esis.flights.f1.spectrum.O_V.wavelength)
    error = na.nominal(position - design.camera.sensor.position_image)

    # within a tenth of a pixel, which is what keeps the recorded value
    # honest without pinning it to a particular raytrace
    assert np.all(np.abs(error.x) < design.camera.sensor.width_pixel / 10)
    assert np.all(np.abs(error.y) < design.camera.sensor.width_pixel / 10)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built(num_distribution: int):
    result = esis.flights.f1.optics.as_built(
        num_distribution=num_distribution,
    )
    assert isinstance(result, esis.optics.abc.AbstractInstrument)

    sensor = result.camera.sensor
    wavelength = esis.flights.f1.spectrum.O_V.wavelength

    # the line is put where the sensor says it should be
    error = na.nominal(result.position_line(wavelength) - sensor.position_image)
    assert np.all(np.abs(error.x) < sensor.width_pixel / 100)
    assert np.all(np.abs(error.y) < sensor.width_pixel / 100)

    # which the model it was aligned from is eight pixels away from
    as_built = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution
    )
    error_built = na.nominal(as_built.position_line(wavelength) - sensor.position_image)
    assert np.all(np.abs(error_built.x) > 5 * sensor.width_pixel)

    # Focusing alone lands much closer than that, since moving the grating to
    # correct the focus also moves the image, and the two nearly cancel. It
    # is not close enough: a couple of pixels is tens of kilometers per
    # second of apparent Doppler shift.
    focused = esis.flights.f1.optics._as_built_focused(
        num_distribution=num_distribution,
    )
    error_focused = na.nominal(
        focused.position_line(wavelength) - sensor.position_image
    )
    assert np.all(np.abs(error_focused.x) > np.abs(error.x))

    # and it is still focused: the gratings moved along z as they did for
    # `_as_built_focused`, and only rotated by seconds of arc
    dz = na.nominal(result.grating.translation.z - as_built.grating.translation.z)
    assert np.all(dz > 0.3 * u.mm)
    assert np.all(dz < 0.9 * u.mm)

    dyaw = na.nominal(result.grating.yaw - as_built.grating.yaw)
    assert np.all(np.abs(dyaw) < 1 * u.arcmin)

    dpitch = na.nominal(result.grating.pitch - as_built.grating.pitch)
    assert np.all(np.abs(dpitch) < 1 * u.arcmin)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built_radius_grating(num_distribution: int):
    """The gratings which were built are concave, as the designed ones are."""
    # the radius does not depend on where the alignment puts the grating, so
    # this asks the model which has not paid to be placed
    result = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution,
    )
    design = esis.flights.f1.optics.design(
        num_distribution=num_distribution,
    )

    # the measured figure of each grating sits on top of its spherical sag
    radius = result.grating.sag.base.radius

    # a concave surface has a negative radius of curvature in the sag
    # convention, and a grating stored with a positive one is convex, which
    # sends the light somewhere else entirely
    assert np.all(radius < 0)

    # The gratings which were built are the gratings which were designed, to
    # within a millimeter. Compared against the radius the design asked for
    # rather than against a sample of its tolerance, since the samples are
    # gratings which might have been made and these are the ones which were.
    radius_design = na.nominal(design.grating.sag.radius)
    assert np.all(np.abs(radius - radius_design) < 1 * u.mm)


@pytest.mark.parametrize("optic", ["primary_mirror", "grating"])
@pytest.mark.parametrize("name", ["slope_error", "roughness", "microroughness"])
def test_as_built_figure_and_finish(optic: str, name: str) -> None:
    """
    The figure and finish of each optic as built, against its specifications.

    The measurements are those of the primary mirror and of each grating, and
    the instrument which flew carries them through its alignment. A grating
    is measured on its own, so the measurements of the gratings are along the
    axis of the channels, beside the serial number of each.

    Each meets its specification except the slope error of the primary
    mirror. The vendor's measurement of it met the specification, but our own
    measurement of the mirror, which the model carries, does not.
    """
    design = esis.flights.f1.optics.design(num_distribution=0)
    as_built = esis.flights.f1.optics.as_built(num_distribution=0)

    specified = getattr(getattr(design, optic), name)
    measured = getattr(getattr(as_built, optic), name)
    assert specified is not None
    assert measured is not None
    if (optic, name) == ("primary_mirror", "slope_error"):
        assert np.all(measured > specified)
    else:
        assert np.all(measured <= specified)

    if optic == "grating":
        assert na.shape(measured) == na.shape(as_built.grating.serial_number)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built_figure_primary(num_distribution: int) -> None:
    """
    The primary mirror as built carries our measurement of its figure.

    The map sits on top of the designed sag profile as it was measured, NaN
    where it was not, and the slope error of the mirror is worked out from
    the map over its clear aperture.
    """
    design = esis.flights.f1.optics.design(num_distribution=num_distribution)
    result = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution,
    )
    figure = esis.flights.f1.optics.primaries.figures.figure_measurement()

    sag = result.primary_mirror.sag
    sag_design = design.primary_mirror.sag
    assert isinstance(sag, optika.sags.FigureErrorSag)
    assert isinstance(sag.base, optika.sags.ParabolicSag)
    assert np.all(sag.base.focal_length == sag_design.focal_length)
    assert sag.axis_ == ("primary_x", "primary_y")
    assert np.all(sag.figure_error.inputs == figure.inputs)
    measured = np.isfinite(figure.outputs)
    assert np.all(np.isfinite(sag.figure_error.outputs) == measured)
    assert np.all(np.where(measured, sag.figure_error.outputs == figure.outputs, True))
    assert sag.parameters_slope_error is sag.base.parameters_slope_error
    assert sag.parameters_roughness is sag.base.parameters_roughness
    assert sag.parameters_microroughness is sag.base.parameters_microroughness

    clear = result.primary_mirror.surface.aperture(
        na.Cartesian3dVectorArray(figure.inputs.x, figure.inputs.y, 0 * u.mm)
    )
    slope_error = optika.metrology.slope_error(
        figure_error=na.FunctionArray(
            inputs=figure.inputs,
            outputs=np.where(clear, figure.outputs, np.nan),
        ),
        parameters=sag_design.parameters_slope_error,
        axis=("primary_x", "primary_y"),
    )
    assert np.all(result.primary_mirror.slope_error == slope_error)
    assert np.isclose(slope_error.ndarray, 1.125 * u.urad, rtol=1e-3, atol=0)


def test_as_built_figure_primary_rays() -> None:
    """
    The measured figure of the primary mirror moves no ray.

    The map does not tilt the surface, and the primary mirror is not a stop.
    """
    instrument = esis.flights.f1.optics.as_built(num_distribution=0)
    without = copy.deepcopy(instrument)
    without.primary_mirror.sag = without.primary_mirror.sag.base

    rays = instrument.system.raytrace().outputs
    rays_without = without.system.raytrace().outputs
    assert np.all(rays.position == rays_without.position)
    assert np.all(rays.direction == rays_without.direction)
    assert np.all(rays.intensity == rays_without.intensity)


@pytest.mark.parametrize("num_distribution", [0, 11])
def test_as_built_figure_grating(num_distribution: int) -> None:
    """
    Each grating as built carries our measurement of its figure.

    The map of each grating sits on top of its spherical sag profile, with
    its measured radius, NaN where it was not measured, and the slope error
    of each grating is worked out from its map over its clear aperture.
    """
    design = esis.flights.f1.optics.design(num_distribution=num_distribution)
    result = esis.flights.f1.optics.as_built_unfocused(
        num_distribution=num_distribution,
    )
    grating = result.grating
    figure = esis.flights.f1.optics.gratings.figures.figure_measurement(
        manufacturing_number=grating.manufacturing_number,
        aperture=design.grating.surface.aperture,
    )

    sag = grating.sag
    sag_design = design.grating.sag
    assert isinstance(sag, optika.sags.FigureErrorSag)
    assert isinstance(sag.base, optika.sags.SphericalSag)
    assert sag.axis_ == ("grating_x", "grating_y")
    assert np.all(sag.figure_error.inputs == figure.inputs)
    measured = np.isfinite(figure.outputs)
    assert np.all(np.isfinite(sag.figure_error.outputs) == measured)
    assert np.all(np.where(measured, sag.figure_error.outputs == figure.outputs, True))
    assert sag.parameters_slope_error is sag.base.parameters_slope_error
    assert sag.parameters_roughness is sag.base.parameters_roughness
    assert sag.parameters_microroughness is sag.base.parameters_microroughness

    slope_error = optika.metrology.slope_error(
        figure_error=figure,
        parameters=sag_design.parameters_slope_error,
        axis=("grating_x", "grating_y"),
    )
    # the sag works it out from the same map, to within the last few bits
    assert np.all(np.isclose(grating.slope_error, slope_error, rtol=1e-12, atol=0))
    assert grating.slope_error.shape == grating.manufacturing_number.shape


def test_as_built_aperture_grating() -> None:
    """
    The stop of each channel as built is the clear aperture of its grating.

    It is the clear aperture which the interferograms of the grating show,
    rather than that of the drawing.
    """
    design = esis.flights.f1.optics.design(num_distribution=0)
    grating = esis.flights.f1.optics.as_built_unfocused(num_distribution=0).grating
    vertices = esis.flights.f1.optics.gratings.figures.aperture_measurement(
        manufacturing_number=grating.manufacturing_number,
        aperture=design.grating.surface.aperture,
    )
    assert np.all(grating.vertices.x == vertices.x)
    assert np.all(grating.vertices.y == vertices.y)

    surface = grating.surface
    assert surface.is_pupil_stop
    assert isinstance(surface.aperture, optika.apertures.PolygonalAperture)
    assert np.all(surface.aperture.vertices.x == vertices.x)
    assert np.all(surface.aperture.vertices.y == vertices.y)


def test_as_built_figure_grating_rays() -> None:
    """
    The measured figure of the gratings moves the rays by no more than its height.

    The maps do not tilt the surfaces, but the gratings are the stop, and the
    rays start from their surfaces.
    """
    instrument = esis.flights.f1.optics.as_built(num_distribution=0)
    without = copy.deepcopy(instrument)
    without.grating.sag = without.grating.sag.base

    rays = instrument.system.raytrace().outputs
    rays_without = without.system.raytrace().outputs
    height = np.nanmax(np.abs(instrument.grating.sag.figure_error.outputs))
    assert np.all((rays.position - rays_without.position).length <= height)
    assert np.all(rays.intensity == rays_without.intensity)


def test_field_stop_vertices() -> None:
    result = esis.flights.f1.optics.field_stop_vertices()
    assert na.shape(result) == dict(vertex=8)
    design = esis.flights.f1.optics.as_built().field_stop.aperture.vertices
    radius_design = np.sqrt(na.nominal(design.x) ** 2 + na.nominal(design.y) ** 2)
    radius = np.sqrt(result.x**2 + result.y**2)
    # an octagon of the design's size, moved by microns rather than millimeters
    assert np.all(np.abs(radius - radius_design.mean()) < 20 * u.um)


def test_field_stop_vertices_units(tmp_path: pathlib.Path) -> None:
    """A table in another unit is converted, not relabelled as millimeters."""
    table = astropy.table.QTable(
        dict(x=[1000.0, -1000.0, 0.0] * u.um, y=[0.0, 0.0, 1500.0] * u.um)
    )
    path = tmp_path / "stop.ecsv"
    table.write(path, format="ascii.ecsv")
    result = esis.flights.f1.optics.field_stop_vertices(path)
    assert na.shape(result) == dict(vertex=3)
    assert np.allclose(result.x.ndarray, [1, -1, 0] * u.mm)
    assert np.allclose(result.y.ndarray, [0, 0, 1.5] * u.mm)


def test_distortion_fit() -> None:
    result = esis.flights.f1.optics.distortion_fit()
    assert isinstance(result, esis.optics.abc.AbstractInstrument)
    assert result.field_stop.vertices is not None
    assert result.grating.vertices is not None
    # the vertices of the measured stops are not an axis of the instrument
    assert "vertex" not in result.shape
    # the fitted model is exact: no Monte Carlo sample of the as-built
    # tolerances survives into where the light lands
    position = result.system.rayfunction_default.outputs.position
    assert not isinstance(position.x, na.AbstractUncertainScalarArray)
    assert not isinstance(position.y, na.AbstractUncertainScalarArray)


def test_distortion_fit_axis_time():
    result = esis.flights.f1.optics.distortion_fit(axis_time="time")
    assert na.shape(result.pitch) == dict(channel=4, time=30)
    reference = esis.flights.f1.optics.distortion_fit()
    delta = result.yaw - reference.yaw
    # the yaw drifted monotonically through the flight, changing sign at the
    # reference frame
    assert np.all(delta[dict(time=0, channel=0)] > 0 * u.arcsec)
    assert np.all(delta[dict(time=~0, channel=0)] < 0 * u.arcsec)
    assert np.all(np.abs(delta[dict(time=15)]) < 0.01 * u.arcsec)
    # the pointing is the payload's, common to the channels
    assert np.all(np.abs(delta - delta.mean("channel")) < 1e-6 * u.arcsec)
    # each channel views the Sun through its own sector of the primary, and
    # the focus of each sector has its own history: zero at the reference
    # frame, tens of microns apart at the first frame, and channel 1's
    # sector moves by more than 30 um over the flight
    z = (
        result.primary_mirror.translation.z - reference.primary_mirror.translation.z
    ).to(u.um)
    assert na.shape(z) == dict(time=30, channel=4)
    assert np.all(np.abs(z[dict(time=15)]) < 1e-6 * u.um)
    first = z[dict(time=0)]
    assert first.max() - first.min() > 15 * u.um
    assert np.abs(z[dict(time=~0, channel=1)] - z[dict(time=0, channel=1)]) > 30 * u.um


def test_distortion_fit_tables_record_environment():
    # every committed table names the environment and the seed that
    # produced it, so that the run can be repeated
    directory = pathlib.Path(esis.flights.f1.optics._instruments._instruments.__file__)
    paths = sorted((directory.parent / "_data").glob("*.ecsv"))
    assert paths
    for path in paths:
        table = astropy.table.QTable.read(path, format="ascii.ecsv")
        environment = table.meta.get("environment")
        assert environment is not None, path.name
        assert "optika" in environment["checkouts"], path.name
        assert "optika" in environment["packages"], path.name
        assert isinstance(table.meta.get("seed"), int), path.name


def test_distortion_fit_sensor_terms():
    # the loaded reference carries the sensor placement (zero for a file
    # written before it existed) and the primary displacement is measured
    # from the nominal focal length
    result = esis.flights.f1.optics.distortion_fit()
    parameters = esis.optics.DistortionParameters.from_instrument(result)
    assert na.shape(parameters) == dict(channel=4)
    z = na.value(parameters.z_sensor)
    assert np.all(np.isfinite(np.asarray(getattr(z, "ndarray", z))))


def test_distortion_fit_bounds():
    instrument = esis.flights.f1.optics.design(num_distribution=0)
    parameters = esis.optics.DistortionParameters.from_instrument(instrument)
    lower, upper = esis.flights.f1.optics.distortion_fit_bounds(parameters)
    lb, ub = na.pack(lower).ndarray, na.pack(upper).ndarray
    x = na.pack(parameters).ndarray
    assert lb.shape == ub.shape == x.shape
    # every parameter starts within its box, and no box is degenerate
    assert np.all(lb <= x)
    assert np.all(x <= ub)
    assert np.all(ub > lb)
    # the sensor terms are bounded about wherever the sensor is
    assert np.all(upper.yaw_sensor - parameters.yaw_sensor == 3 * u.deg)
    assert np.all(parameters.yaw_sensor - lower.yaw_sensor == 3 * u.deg)
    assert np.all(upper.z_sensor == parameters.z_sensor + 10 * u.mm)


def test_distortion_fit_windows():
    """
    Check that the committed reference puts the windows where it says.

    The reference table records the centre of every window as the fit
    left it; a change in the optics library that moves the image, such as
    the roll bug of optika 2.7, shows up here as a shift of every window.
    """
    import astropy.table
    from esis.flights.f1.optics._instruments import _instruments

    table = astropy.table.QTable.read(
        _instruments._directory_data / "distortion_reference.ecsv",
        format="ascii.ecsv",
    )
    from esis.flights.f1.optics._fits import _fits

    # the fit traces the idealized as-built model, whose uncertain ruling
    # coefficients are stripped, with the field stop it measured; the
    # committed parameters go back onto it
    base = _fits._base(None)
    base.field_stop.vertices = esis.flights.f1.optics.field_stop_vertices()
    model = esis.optics.DistortionParameters.from_file(
        _instruments._directory_data / "distortion_reference.ecsv"
    ).to_instrument(base)
    for c, centers in enumerate(table.meta["windows"]):
        channel = model[dict(channel=c)]
        linear = channel.system.linearize(
            wavelength=channel.wavelength, degree=2, field_stop=True
        )
        for i, (x, y) in enumerate(centers):
            footprint = linear.footprint(channel.wavelength[dict(wavelength=i)])
            cx, cy = _fits._center(footprint)
            assert abs(cx - x) < 1
            assert abs(cy - y) < 1
