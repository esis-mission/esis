import csv
import pathlib
import functools
import numpy as np
import astropy.units as u
import astropy.time
import astropy.table
import soho
import esis
from ..._sumer import path_sumer
from ....spectrum import O_V

__all__ = [
    "passes_sumer",
    "scene_sumer",
]

_path_passes = pathlib.Path(__file__).parent / "passes_sumer.csv"
"""The table of the passes, which :func:`passes_sumer` reads."""

_tolerance_start = 60 * u.s
"""
How far from the start of a pass a time may be to name it,
so that it can be given to the minute.
"""

_velocity_search = 200 * u.km / u.s
"""
How far from where the files put O V the line is looked for,
since the wavelength scale of some of the passes is off by as much as
17 columns, about 170 km/s, such as those of 1996 August, 2005 May and
October, and 2007 November.

It finds the same line in every pass as a search within 190 or 210 km/s.
"""


@functools.cache
def _rows() -> tuple[dict[str, str], ...]:
    """Return the rows of the table of the passes, as text."""
    with open(_path_passes, newline="") as f:
        return tuple(csv.DictReader(f))


def passes_sumer() -> astropy.table.QTable:
    """
    Return the passes of SUMER which the training set of ESIS was made from.

    The passes are rasters of O V 629.7 Angstroms of the Solar Ultraviolet
    Measurements of Emitted Radiation (SUMER) spectrograph,
    from which the training set of the neural-network inversion of ESIS was
    made, one row for each pass, in order of their start.

    A pass is one sweep of the slit of SUMER across its field.
    A sequence of SUMER which sweeps its field more than once is split into
    passes where the slit turns back or jumps,
    and only some of the passes of a sequence which repeats are listed,
    since they are much alike.
    Every pass the training set was made from is listed,
    and the column ``used`` marks those which are still used:
    not a pass whose scene, from :func:`scene_sumer`, reaches less than
    60 kilometers per second on either side of O V,
    nor a sequence which holds the slit still for most of its exposures,
    which is a series in time rather than a map.

    The columns are:

    ``time_start``, ``time_stop``
        The start of the first exposure of the pass,
        and the time before which its last exposure started.
    ``file``
        The level-1 file of SUMER which holds the pass,
        in :func:`~esis.flights.f1.data.path_sumer`.
    ``exposure``
        The exposure time of each exposure.
    ``slit``
        The slit, as the files of SUMER name it.
    ``study``, ``objective``
        The study which observed the pass, and its science objective,
        from ESA's catalogue of SOHO.
    ``kind``
        ``"qs"`` for quiet Sun, coronal holes, and the network,
        ``"ar"`` for active regions, sunspots, and loops.
    ``polar``
        Whether the pass is a scan of a polar coronal hole,
        whose slit has stripes, which :func:`scene_sumer` removes by default.
    ``split``
        ``"train"``, ``"validation"``, or ``"test"``:
        the part of the training set the frames of the pass went into.
        Whole sequences were held out for validation and testing,
        so a pass held out has no near twin among those trained on.
    ``num_exposure``
        The number of exposures of the pass.
    ``used``
        Whether the pass is used,
        by the rule above, as :func:`scene_sumer` makes the scenes now:
        147 of the 161 passes.
        Those not used are 1996-05-07T16:39, 1996-05-07T17:44,
        1996-05-09T11:07, 1996-07-22T07:29, 1996-07-23T07:24,
        1996-07-23T08:04, 1996-07-24T10:26, 1996-07-24T11:05,
        1996-07-25T09:02, 1996-07-25T09:41, 1996-07-26T09:29,
        2005-10-16T18:38, and 2007-11-09T03:56,
        whose windows are too narrow,
        and 1997-04-23T13:44, which holds the slit still.
        If :func:`scene_sumer` changes how far a scene reaches,
        this column is to be found again.
    ``tilt``
        Whether :func:`scene_sumer` removes the tilt of O V along the slit
        from the pass by default,
        where the tilt is taken to be instrumental: 47 of the 161 passes.
        They are the passes of the quiet Sun, coronal holes, and filaments
        whose field lies within 900 arcseconds of the center of the disk,
        as the catalogue of SOHO gives it,
        and the filament 2007-11-09T03:56 and the coronal hole
        2007-11-10T16:41, whose fields reach 983 and 961 arcseconds
        but whose images show no limb.
        The tilt is kept in the passes of active regions,
        the jet 1996-10-08T06:46,
        and the active-region studies 2005-05-17T08:57 and 2005-05-19T08:39,
        whose flows a straight line along the slit would remove,
        and in the other passes near or beyond the limb
        and the scans of the polar coronal holes,
        where it would also remove the real change of the shift of O V
        toward the limb.
        A known instrumental tilt can't be taken out of them instead,
        since it changes from one campaign of SUMER to the next,
        from about 0 to 25 kilometers per second per 100 arcseconds
        in the passes near the center of the disk.
    """
    rows = _rows()
    return astropy.table.QTable(
        {
            "time_start": astropy.time.Time([row["time_start"] for row in rows]),
            "time_stop": astropy.time.Time([row["time_stop"] for row in rows]),
            "file": [row["file"] for row in rows],
            "exposure": [float(row["exposure"]) for row in rows] * u.s,
            "slit": [row["slit"] for row in rows],
            "study": [row["study"] for row in rows],
            "objective": [row["objective"] for row in rows],
            "kind": [row["kind"] for row in rows],
            "polar": [row["polar"] == "true" for row in rows],
            "split": [row["split"] for row in rows],
            "num_exposure": [int(row["num_exposure"]) for row in rows],
            "used": [row["used"] == "true" for row in rows],
            "tilt": [row["tilt"] == "true" for row in rows],
        }
    )


def _pass(time: astropy.time.Time) -> astropy.table.Row:
    """
    Return the pass which starts at a time, or else which holds it.

    The start may be off by up to :data:`_tolerance_start`.

    Parameters
    ----------
    time
        The time.

    Raises
    ------
    ValueError
        If no pass starts at or holds the time.
    """
    table = passes_sumer()
    offset = np.abs((table["time_start"] - time).to(u.s))
    nearest = int(np.argmin(offset))
    if offset[nearest] <= _tolerance_start:
        return table[nearest]
    holds = np.flatnonzero((table["time_start"] <= time) & (time < table["time_stop"]))
    if holds.size:
        return table[int(holds[0])]
    raise ValueError(
        f"No pass of the table starts at or holds {time.isot}; "
        f"the nearest starts at {table['time_start'][nearest].isot}."
    )


def scene_sumer(
    time_start: str | astropy.time.Time,
    time_stop: None | str | astropy.time.Time = None,
    velocity_max: None | u.Quantity = None,
    num_continuum: None | int = 3,
    velocities_neighbour: None | u.Quantity = [-175, +215] * u.km / u.s,
    height_neighbour_max: float = 0.15,
    fill: None | u.Quantity = None,
    remove_bad_steps: bool = True,
    trim_slit: bool = True,
    remove_stripes: None | bool = None,
    remove_drift: bool = True,
    remove_trend: None | bool = None,
    remove_tilt: None | bool = None,
    axis_detector_x: str = "detector_x",
    axis_detector_y: str = "detector_y",
    axis_velocity: str = "velocity",
) -> soho.sumer.SpectrographObservation:
    r"""
    Create a synthetic scene of the :math:`\text{O\,V}\;630\,\AA` line from SUMER.

    The scene is a raster of the Solar Ultraviolet Measurements of Emitted
    Radiation (SUMER) spectrograph, which observed the line itself,
    in the second order of its grating.

    The level-1 files are those of :func:`~esis.flights.f1.data.path_sumer`,
    loaded with :meth:`~soho.sumer.SpectrographObservation.from_level1`,
    which puts the zero of the velocities at the mean position of the line,
    since SUMER has no absolute wavelength scale,
    looking for it within 200 kilometers per second of where the files put it,
    since the scale of some of the files is off by as much as 17 columns.
    Bad raster steps are replaced, the rows beyond the ends of the slit are
    left out, the stripes of the scans of the polar coronal holes are
    removed, so is the periodic drift of the line with time in the passes
    long enough to measure it, and so are the steady trend of the line with
    time and the tilt of the line along the slit in the passes of the quiet
    Sun, coronal holes, and filaments on the disk,
    before :func:`~esis.data.synth.scene_sumer_observation` makes
    the scene, which subtracts the neighbouring lines of O V where they are
    weak, so that its wings are kept as far as the window reaches,
    the same distance on both sides.

    Parameters
    ----------
    time_start
        The start of a pass of :func:`passes_sumer`, to within a minute,
        or a time during it, which names the pass.
        If `time_stop` is given, it is also the earliest start of the
        exposures, and need not name a pass.
    time_stop
        If :obj:`None`, the pass named by `time_start` is used.
        Otherwise, every exposure on O V which started before it is used,
        with the exposure time and slit of the pass named by `time_start`,
        or whatever they are if it names none,
        which must then be the same for all of them.
    velocity_max
        The largest speed of the scene,
        as in :func:`~esis.data.synth.scene_sumer_observation`.
    num_continuum
        The number of the darkest columns the continuum is measured from,
        as in :func:`~esis.data.synth.scene_sumer_observation`.
    velocities_neighbour
        Where the neighbouring lines of O V are expected,
        as in :func:`~esis.data.synth.scene_sumer_observation`.
    height_neighbour_max
        The height above which a neighbouring line is not subtracted,
        as in :func:`~esis.data.synth.scene_sumer_observation`.
    fill
        The radiance of the voxels which SUMER did not observe,
        as in :func:`~esis.data.synth.scene_sumer_observation`.
    remove_bad_steps
        Whether to replace bad raster steps,
        with :meth:`~soho.sumer.SpectrographObservation.remove_bad_steps`.
    trim_slit
        Whether to leave out the rows beyond the ends of the slit,
        with :meth:`~soho.sumer.SpectrographObservation.trim_slit`.
    remove_stripes
        Whether to remove the stripes along the slit,
        with :meth:`~soho.sumer.SpectrographObservation.remove_stripes`.
        If :obj:`None`, they are removed from the scans of the polar coronal
        holes, which the column ``polar`` of :func:`passes_sumer` marks,
        and not if `time_start` names no pass of it.
    remove_drift
        Whether to remove the periodic drift of the line with time,
        an instrumental shift of the whole slit which rises and falls with a
        period of about two hours, by as much as 1.6 to 2.9 kilometers per
        second in most of the long passes of 1996 and 1997,
        with :meth:`~soho.sumer.SpectrographObservation.remove_drift`,
        which fits a sinusoid of 1.75 to 2.5 hours, with a straight line,
        to the median shift of each exposure, and removes the sinusoid alone.
        It leaves alone the passes whose exposures measured span less than
        four hours, in which a sinusoid could not be told from the change of
        the line toward the limb,
        and those whose sinusoid fits best at the shortest or the longest
        period tried,
        so it changes 27 of the passes of :func:`passes_sumer`:
        the scans of the polar coronal holes of 1996 which stay on the disk
        for five hours or more, but for 1996-07-28T16:51,
        and the passes 1996-09-16T16:07 and 1997-04-23T13:44.
        It moves the wavelengths of each exposure rather than resampling its
        spectrum.
    remove_trend
        Whether to remove the steady trend of the line with time,
        an instrumental shift of the whole slit which changes the line by
        0.9 to 7.6 kilometers per second from the start to the end of 21 of
        the 24 passes of the quiet Sun, coronal holes, and filaments on the
        disk which last 0.7 hours or more,
        with :meth:`~soho.sumer.SpectrographObservation.remove_trend`,
        which fits a plane in time and along the slit to the median shifts
        of blocks of exposures and rows, once the periodic drift is removed,
        and removes its slope in time,
        along with the gradient which the rotation of the Sun puts across
        the raster, no more than 0.6 kilometers per second.
        It leaves alone the passes whose exposures measured span less than
        half an hour, in which the Sun scatters the line about as much as the
        instrument can change it.
        It moves the wavelengths of each exposure rather than resampling its
        spectrum.
        If :obj:`None`, it is removed from the passes which the column
        ``tilt`` of :func:`passes_sumer` marks, as the tilt is,
        so it changes the 24 of them which last half an hour or more,
        but not from the scans of the polar coronal holes,
        whose shift of O V mostly goes to the blue as they step out toward
        the limb and to the red as they step in,
        nor if `time_start` names no pass.
    remove_tilt
        Whether to remove the tilt of the line along the slit,
        an instrumental shift which changes from one end of the slit to the
        other by as much as 20 kilometers per second in some passes,
        with :meth:`~soho.sumer.SpectrographObservation.remove_tilt`,
        which assumes that the Sun itself has no such gradient.
        It moves the wavelengths of each row rather than resampling its
        spectrum,
        and the spectra are resampled once, after all of the corrections,
        onto one set of wavelengths, by
        :func:`~esis.data.synth.scene_sumer_observation`,
        which widens the line by up to half a kilometer per second,
        by an amount which changes from one pixel to the next.
        If :obj:`None`, it is removed from the passes which the column
        ``tilt`` of :func:`passes_sumer` marks,
        those of the quiet Sun, coronal holes, and filaments on the disk,
        but not from those of active regions, whose flows it would remove,
        nor from those near the limb or the scans of the polar coronal holes,
        where the shift of O V changes toward the limb,
        nor if `time_start` names no pass.
    axis_detector_x
        The logical axis corresponding to the steps of the raster.
    axis_detector_y
        The logical axis corresponding to the position along the slit.
    axis_velocity
        The logical axis corresponding to changes in line-of-sight velocity.

    Examples
    --------
    Load the pass of the quiet Sun near disk center which is held out of the
    training set for testing, and display it as a false-color image.

    .. jupyter-execute::

        import esis

        scene = esis.flights.f1.data.synth.scene_sumer("1996-09-16T16:07")

        scene.show();
    """
    start = astropy.time.Time(time_start)
    if time_stop is None:
        row = _pass(start)
        start = row["time_start"]
        stop = row["time_stop"]
    else:
        stop = astropy.time.Time(time_stop)
        try:
            row = _pass(start)
        except ValueError:
            row = None
    timedelta = None if row is None else row["exposure"]
    slit = None if row is None else row["slit"]
    polar = row is not None and bool(row["polar"])
    tilt = row is not None and bool(row["tilt"])

    observation = soho.sumer.SpectrographObservation.from_level1(
        path=path_sumer(start, stop),
        wavelength=O_V.wavelength,
        order=2,
        time_start=start,
        time_stop=stop,
        timedelta=timedelta,
        slit=slit,
        velocity_search=_velocity_search,
        axis_wavelength=axis_velocity,
        axis_detector_x=axis_detector_x,
        axis_detector_y=axis_detector_y,
    )
    if remove_bad_steps:
        observation = observation.remove_bad_steps()
    if trim_slit:
        observation = observation.trim_slit()
    if remove_stripes is None:
        remove_stripes = polar
    if remove_stripes:
        observation = observation.remove_stripes()
    if remove_drift:
        observation = observation.remove_drift()
    if remove_trend is None:
        remove_trend = tilt
    if remove_trend:
        observation = observation.remove_trend()
    if remove_tilt is None:
        remove_tilt = tilt
    if remove_tilt:
        observation = observation.remove_tilt()

    return esis.data.synth.scene_sumer_observation(
        observation=observation,
        velocity_max=velocity_max,
        num_continuum=num_continuum,
        velocities_neighbour=velocities_neighbour,
        height_neighbour_max=height_neighbour_max,
        fill=fill,
    )
