from typing import Self
import dataclasses
import numpy as np
import named_arrays as na
import esis
from .. import abc
from .. import Level_0

__all__ = [
    "Level_1",
]


@dataclasses.dataclass(eq=False, repr=False)
class Level_1(
    abc.AbstractChannelData,
):
    """
    ESIS images represented in terms of photoelectrons collected by the sensor.

    This class is intended to be created from an instance of :class:`Level_0`
    using the :meth:from_level_0` method.
    """

    instrument: None | esis.optics.Instrument = None
    """A model of the optical system associated with these images."""

    @classmethod
    def from_level_0(
        cls,
        a: Level_0,
        instrument: None | esis.optics.Instrument = None,
    ) -> Self:
        """
        Create a new instance of this class from an instance of :class:`Level_0`.

        This function applies the following operations to the :class:`Level_0` data:

        * Removes the bias (or pedestal) using :meth:`~esis.data.Level_0.unbiased`.
        * Removes the non-active pixels using  :meth:`~esis.data.Level_0.active`.
        * Converts the signal to electrons using :meth:`~esis.data.Level_0.electrons`.
        * Keeps only the solar images, :attr:`~esis.data.Level_0.lights`.
        * Removes the dark signal by subtracting the master dark, the mean
          over time of the despiked :attr:`~esis.data.Level_0.darks`.
        * Removes the cosmic ray spikes using :meth:`~esis.data.Level_0.despiked`.

        The first three steps act on each image on its own, so they are
        applied to :attr:`~esis.data.Level_0.darks` and to
        :attr:`~esis.data.Level_0.lights` separately instead of to the whole
        sequence. The result is the same as converting the whole sequence and
        subtracting its :attr:`~esis.data.Level_0.dark`, but the images
        between them are never converted, which keeps the memory this needs
        to a minimum.

        Parameters
        ----------
        a
            An instance of :class:`Level_0` to convert.
        instrument
            A model of the ESIS instrument to associate with these observations.
        """
        dark = _electrons(a.darks).despiked.mean(axis=a.axis_time)
        a = _electrons(a.lights)
        a = a - dark.outputs
        a = a.despiked

        return cls(
            inputs=a.inputs,
            outputs=a.outputs[{a.axis_y: slice(None, None, -1)}],
            instrument=instrument,
            axis_time=a.axis_time,
            axis_channel=a.axis_channel,
            axis_x=a.axis_x,
            axis_y=a.axis_y,
        )

    def where_shadow(
        self,
        num_search: int = 50,
        threshold: float = 0.8,
        margin_x: int = 10,
        margin_y: int = 2,
    ) -> na.AbstractScalar:
        """
        Find the pixels which the mask of the storage region of each sensor shades.

        Each sensor works in frame-transfer mode, so a mask covers the regions
        which store its image while it is read out.
        The mask also shades part of the image itself:

        * the rows nearest the top and the bottom of the sensor,
          which lie under the edge of the mask by design,
          :attr:`~msfc_ccd.TeledyneCCD230.num_masked` of them at each end;
        * the first columns of the sensor, since the mask is not quite
          aligned with it, a different number in each channel.

        The images are nearly dark in these pixels,
        where a model of the instrument expects light,
        so they are to be left out of any comparison of the images with a model.

        The number of shaded columns is measured from the images.
        The signal of a column is its median over time and over the middle
        half of the rows, and the shadow ends at the first of the `num_search`
        columns nearest the start of the rows whose signal is at least
        `threshold` times the median signal of the ``4 * num_search`` columns
        past them.
        If none is, all the columns searched are shaded.

        The edge of the shadow is not straight:
        in the images of the first flight it moves by up to 10 columns
        from the bottom of a sensor to its top, and the shadow fades over
        about two columns.
        So `margin_x` more columns are shaded, and `margin_y` more rows,
        since the row past the masked ones is dimmer than the rest too.

        The result is :obj:`True` in the shaded pixels,
        along the channels and the two axes of the sensor,
        and is the same for every image.

        Parameters
        ----------
        num_search
            The number of columns, from the start of each row,
            in which to search for the end of the shadow.
        threshold
            The fraction of the signal of the columns past those searched
            which a column out of the shadow holds.
        margin_x
            The number of columns to shade past the end of the shadow.
        margin_y
            The number of rows to shade past the masked rows.

        Raises
        ------
        ValueError
            If :attr:`instrument` is :obj:`None`,
            since its camera gives the number of masked rows.
        """
        if self.instrument is None:
            raise ValueError(
                "The number of masked rows is that of the sensor of the camera "
                "of `instrument`, which is `None`."
            )
        num_masked = self.instrument.camera.sensor.num_masked

        axis_x = self.axis_x
        axis_y = self.axis_y

        outputs = self.outputs
        shape = outputs.shape
        num_y = shape[axis_y]

        # the signal of each column near the start of the rows
        near = {
            axis_x: slice(None, 5 * num_search),
            axis_y: slice(num_y // 4, 3 * num_y // 4),
        }
        axis_median = tuple(ax for ax in (self.axis_time, axis_y) if ax in shape)
        signal = np.median(outputs[near], axis=axis_median)

        signal_searched = signal[{axis_x: slice(None, num_search)}]
        signal_past = np.median(signal[{axis_x: slice(num_search, None)}], axis=axis_x)
        lit = signal_searched >= threshold * signal_past

        # the first column out of the shadow,
        # or the number searched if none of them is
        width = np.where(
            np.any(lit, axis=axis_x),
            np.argmax(lit, axis=axis_x)[axis_x],
            num_search,
        )

        index = outputs.indices
        index_x = index[axis_x]
        index_y = index[axis_y]
        num_shaded_y = num_masked + margin_y

        where_columns = index_x < width + margin_x
        where_rows = (index_y < num_shaded_y) | (index_y >= num_y - num_shaded_y)

        return where_columns | where_rows


def _electrons(a: Level_0) -> Level_0:
    """
    Remove the bias and the non-active pixels of `a` and convert it to electrons.

    Parameters
    ----------
    a
        The images to convert.
    """
    taps = a.taps
    taps = taps.unbiased
    taps = taps.active
    taps = taps.electrons
    return a.from_taps(taps)
