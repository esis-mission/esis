import dataclasses
import pytest
import numpy as np
import astropy.units as u
import named_arrays as na
from ..abc._channel_data_test import AbstractTestAbstractChannelData
import esis

# A copy, so that the rest of the flight's images are not kept alive for the
# whole session by this view of them.
_level_0 = esis.flights.f1.data.level_0()[dict(time=slice(None, None, 8))].copy()

_level_1 = esis.data.Level_1.from_level_0(
    a=_level_0,
    instrument=esis.optics.Instrument(camera=_level_0.camera),
)


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        _level_1,
    ],
)
class TestLevel_1(
    AbstractTestAbstractChannelData,
):

    @pytest.mark.parametrize("margin_x", [0, 10])
    @pytest.mark.parametrize("margin_y", [0, 2])
    def test_where_shadow(
        self,
        a: esis.data.Level_1,
        margin_x: int,
        margin_y: int,
    ) -> None:
        num_search = 50
        result = a.where_shadow(
            num_search=num_search,
            margin_x=margin_x,
            margin_y=margin_y,
        )

        shape = a.outputs.shape
        axes = (a.axis_channel, a.axis_x, a.axis_y)
        assert result.dtype == bool
        assert result.shape == {ax: shape[ax] for ax in axes}

        # the rows under the edge of the mask, at both ends of the sensor
        num_y = shape[a.axis_y]
        num_rows = a.instrument.camera.sensor.num_masked + margin_y
        assert np.all(result[{a.axis_y: slice(None, num_rows)}])
        assert np.all(result[{a.axis_y: slice(num_y - num_rows, None)}])

        # between them, the same columns in every row,
        # all of which are at the start of the rows
        inside = result[{a.axis_y: slice(num_rows, num_y - num_rows)}]
        width = inside.sum(a.axis_x)
        assert np.all(width == width[{a.axis_y: 0}])
        assert np.all(inside == (result.indices[a.axis_x] < width))

        # every sensor of the flight has a shadow, which ends inside the search
        assert np.all(width > margin_x)
        assert np.all(width < num_search + margin_x)

    def test_where_shadow_dark(self, a: esis.data.Level_1) -> None:
        threshold = 0.8
        result = a.where_shadow(threshold=threshold, margin_x=0, margin_y=0)

        # the middle rows of the columns nearest the start of the rows
        num_y = a.outputs.shape[a.axis_y]
        near = {
            a.axis_x: slice(None, 250),
            a.axis_y: slice(num_y // 4, 3 * num_y // 4),
        }
        signal = np.median(a.outputs[near], axis=(a.axis_time, a.axis_y))
        shaded = result[near][{a.axis_y: 0}]

        # the shaded columns are darker than the rest by more than the threshold
        signal_shaded = np.mean(signal, axis=a.axis_x, where=shaded)
        signal_lit = np.median(signal[{a.axis_x: slice(50, None)}], axis=a.axis_x)
        assert np.all(signal_shaded < threshold * signal_lit)

    @pytest.mark.parametrize("num_search", [8, 50])
    def test_where_shadow_known(
        self,
        a: esis.data.Level_1,
        num_search: int,
    ) -> None:
        # an even image which is dark at the start of each row,
        # by a different number of columns in each channel
        shape = a.outputs.shape
        shape = {ax: shape[ax] for ax in (a.axis_channel, a.axis_x, a.axis_y)}
        index = na.indices(shape)
        width = 5 * index[a.axis_channel]
        outputs = np.where(index[a.axis_x] < width, 0, 100) * u.electron
        b = dataclasses.replace(a, outputs=outputs.broadcast_to(shape))

        result = b.where_shadow(num_search=num_search, margin_x=0, margin_y=0)

        # a shadow wider than the search fills it
        num_y = shape[a.axis_y]
        num_masked = a.instrument.camera.sensor.num_masked
        index_y = index[a.axis_y]
        expected = index[a.axis_x] < np.minimum(width, num_search)
        expected = expected | (index_y < num_masked)
        expected = expected | (index_y >= num_y - num_masked)
        assert np.all(result == expected)

    def test_where_shadow_instrument_invalid(self, a: esis.data.Level_1) -> None:
        b = dataclasses.replace(a, instrument=None)
        with pytest.raises(ValueError, match="`instrument`, which is `None`"):
            b.where_shadow()


def test_from_level_0_whole_sequence() -> None:
    """
    Check that converting the dark and solar images separately changes nothing.

    :meth:`esis.data.Level_1.from_level_0` converts them to electrons
    separately, which gives the same images as converting the whole
    sequence only while each step before the dark subtraction acts on each
    image on its own.
    """
    a = _level_0
    taps = a.taps.unbiased.active.electrons
    b = a.from_taps(taps).dark_subtracted.lights.despiked
    b = b.outputs[{b.axis_y: slice(None, None, -1)}]
    assert np.all(_level_1.outputs == b)
