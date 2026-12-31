Introduction
============
The EUV Snapshot Imaging Spectrograph (ESIS) is a NASA
`sounding rocket <https://en.wikipedia.org/wiki/Sounding_rocket>`_ mission
designed to measure the speed of plasma in the
`solar atmosphere <https://en.wikipedia.org/wiki/Sun#Atmosphere>`_.
ESIS was launched from
`White Sands Missile Range <https://en.wikipedia.org/wiki/White_Sands_Missile_Range>`_
on September 30th, 2019, and is planned to launch again in 2027.

.. figure:: _static/esis-rail.avif

    The ESIS instrument on the rail preparing for launch. Image credit: NSROC
    and Catharine Bunn.

ESIS is a
`computed tomography imaging spectrometer (CTIS) <https://en.wikipedia.org/wiki/Computed_tomography_imaging_spectrometer>`_:
four cameras look at the Sun through gratings mounted at different azimuths,
so every camera records a dispersed image of the whole field of view in a
single exposure.
Inverting the four overlapping projections recovers a spatial-spectral cube,
which measures the
`Doppler shift <https://en.wikipedia.org/wiki/Doppler_effect>`_ of the
`spectral lines <https://en.wikipedia.org/wiki/Spectral_line>`_ in the ESIS
passband without ever scanning a slit across the target.

Below is an example of one image captured during the 2019 flight.

.. jupyter-execute::
    :hide-code:

    import matplotlib.pyplot as plt
    import named_arrays as na
    import esis

    a = esis.flights.f1.data.level_1()
    a = a[{a.axis_channel: 2}]

    fig, ax = plt.subplots(
        constrained_layout=True,
        figsize=(8, 4),
        dpi=300,
    )
    ax.set_axis_off()

    vmin = 0
    vmax = a.outputs.percentile(99.9).ndarray.value

    a = a[{a.axis_time: 15}]

    img = na.plt.pcolormesh(
        a.inputs.pixel,
        C=a.outputs.value,
        ax=ax,
        vmin=vmin,
        vmax=vmax,
    )
    ax.text(
        x=0.01,
        y=0.05,
        s=a.channel.ndarray,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="white",
    )
    ax.text(
        x=.99,
        y=0.05,
        s=a.inputs.time.ndarray,
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="white",
    );

|

This library provides a model of the ESIS optical system as well as utilities
to interpret the images in terms of physically-meaningful quantities.

|

Installation
============
ESIS is published on PyPI and can be installed using pip:

.. code-block:: bash

    pip install euv-snapshot-imaging-spectrograph

To work on the package itself, install it from source:

.. code-block:: bash

    git clone https://github.com/esis-mission/esis
    cd esis
    pip install -e .[test]

The Level-0 flight images are too large to ship with the package, so
:func:`esis.flights.f1.data.path_directory` downloads them the first time they
are needed and unpacks them into ``~/.esis/data`` (override with the
``ESIS_DATA_DIR`` environment variable).
Derived products are memoized by ``esis.memory`` under ``~/.esis/cache``.

|

Features
========

- A parametric optical model of ESIS (:mod:`esis.optics`), built on
  :doc:`optika <optika:index>`.
- The design of each flight, and an as-built model of the instrument that flew
  in 2019 (:mod:`esis.flights`).
- A data-reduction pipeline, from raw images to calibrated maps of the incident
  photons (:mod:`esis.data`).
- Synthetic solar scenes made from AIA, IRIS, and SUMER observations, for
  testing inversions against a known truth (:mod:`esis.flights.f1.data.synth`).
- Named axes and automatic uncertainty propagation, using
  :doc:`named-arrays <named_arrays:index>`.

|

Tutorials
=========
A series of notebooks which demonstrate the functionality of this package.

Flight 1 (2019)
---------------
.. toctree::
    :maxdepth: 1

    reports/requirements
    reports/point-spread-function
    reports/throughput
    reports/aia-image-simulation
    reports/level-0
    reports/level-1
    reports/distortion-fit
    reports/mart-iris

Flight 2 (Planned 2027)
-----------------------
.. toctree::
    :maxdepth: 1

    reports/f2/design
    reports/f2/primary
    reports/f2/grating
    reports/f2/coating
    reports/f2/synthetic-image
    reports/f2/atmospheric-transmission

|

API Reference
=============
An in-depth explanation of all the functions, classes, etc. that are implemented
as part of this library.

.. autosummary::
    :toctree: _autosummary
    :template: module_custom.rst
    :recursive:

    esis

|

Citation
========
If you use :mod:`esis` in your research, please cite both the package and the
ESIS mission paper, :cite:t:`Parker2022`.

The citation metadata for the package is kept in
`CITATION.cff <https://github.com/esis-mission/esis/blob/main/CITATION.cff>`_,
which the "Cite this repository" button on the
`GitHub page <https://github.com/esis-mission/esis>`_
can export as BibTeX or APA.

Every release of :mod:`esis` is archived on Zenodo with its own DOI.
The concept DOI,
`10.5281/zenodo.23113153 <https://doi.org/10.5281/zenodo.23113153>`_,
always resolves to the latest version,
and the Zenodo page lists the DOI of every version.
Please include the version of :mod:`esis` that you used,
which is given by ``importlib.metadata.version("euv-snapshot-imaging-spectrograph")``.
The BibTeX entry below uses the concept DOI.
To cite a specific version instead,
replace ``doi`` with the DOI of that version.

.. code-block:: bibtex

    @software{esis,
      author = {Smart, Roy T. and Parker, Jacob D. and Kankelborg, Charles C.},
      title = {esis},
      version = {X.Y.Z},
      doi = {10.5281/zenodo.23113153},
      url = {https://github.com/esis-mission/esis},
    }

The Level-0 flight data is archived separately and should be cited alongside
them:
`doi:10.5281/zenodo.21997280 <https://doi.org/10.5281/zenodo.21997280>`_
(also available as ``esis.flights.f1.data.doi``).

|

Publications
============
The instrument and the results of the first flight are described in the mission
paper, :cite:t:`Parker2022`
(`publisher <https://iopscience.iop.org/article/10.3847/1538-4357/ac8eaa/meta>`_,
`doi:10.3847/1538-4357/ac8eaa <https://doi.org/10.3847/1538-4357/ac8eaa>`_).

|

Future Work
===========
.. toctree::
    :maxdepth: 1

    roadmap.rst

|

References
==========

.. bibliography::

|

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
