import astropy.units as u
import named_arrays as na
import optika
import esis

__all__ = [
    "baffles",
]

position_baffles = [-10.984, -6.984, 5.016, 13.016, 21.016, 29.016] * u.imperial.inch
"""
The distance of each ESIS-II baffle from the field stop along the axis of
symmetry, positive toward the primary mirror.

These are six of the planes at which a plate can be bolted to the ribs of the
optical bench.
"""


def baffles(
    samples_field_stop: int = 101,
    samples_pupil_stop: int = 101,
) -> list[optika.baffles.Baffle]:
    """
    Load the design of the ESIS-II baffles.

    The baffles are six flat plates across the optical bench,
    perpendicular to the axis of symmetry,
    which keep light from reaching the detectors without first reflecting
    off of the primary mirror and a grating.
    Each plate starts out solid, and has an opening cut everywhere the beam
    of :func:`~esis.flights.f2.optics.design` crosses it,
    and everywhere light could travel from the clear aperture of a grating
    to the light-sensitive area of its detector.
    The openings are 1 mm larger than the light on every side,
    and are merged wherever less than 2 mm of the plate would be left
    between them.

    The edge of each plate is not part of this design yet,
    since it depends on how the plate is mounted to the optical bench.

    Parameters
    ----------
    samples_field_stop
        The number of points along each edge of the field stop from which
        rays are traced to find the edge of the beam.
    samples_pupil_stop
        The number of points along each edge of the pupil stop through which
        rays are traced to find the edge of the beam.

    Examples
    --------
    Plot the openings of each baffle,
    as seen looking along the axis of symmetry from the Sun.

    .. jupyter-execute::

        import matplotlib.pyplot as plt
        import astropy.units as u
        import astropy.visualization
        import esis

        # Load the design of the baffles
        baffles = esis.flights.f2.optics.baffles(
            samples_field_stop=21,
            samples_pupil_stop=21,
        )

        # Plot the openings of each baffle
        with astropy.visualization.quantity_support():
            fig, axs = plt.subplots(
                nrows=2,
                ncols=3,
                sharex=True,
                sharey=True,
                figsize=(9, 6),
                constrained_layout=True,
            )
            for ax, baffle in zip(axs.flat, baffles):
                ax.set_aspect("equal")
                ax.set_title(baffle.name)
                baffle.plot(
                    ax=ax,
                    components=("x", "y"),
                    color="black",
                )
    """
    system = esis.flights.f2.optics.design().system

    surfaces = system.surfaces_all
    field_stop = next(s for s in surfaces if s.name == "field stop")
    grating = next(s for s in surfaces if s.name == "grating")
    sensor = system.sensor

    origin = na.Cartesian3dVectorArray() * u.mm
    z_field_stop = field_stop.transformation(origin).z

    result = []
    for i, position in enumerate(position_baffles):
        baffle = optika.baffles.Baffle(
            name=f"baffle {i + 1}",
            margin=1 * u.mm,
            width_web=2 * u.mm,
            transformation=na.transformations.Cartesian3dTranslation(
                z=(z_field_stop + position).to(u.mm),
            ),
        )
        baffle = baffle.cut_beam(
            system=system,
            samples_field_stop=samples_field_stop,
            samples_pupil_stop=samples_pupil_stop,
        )
        baffle = baffle.cut_loft(grating, sensor)
        result.append(baffle)

    return result
