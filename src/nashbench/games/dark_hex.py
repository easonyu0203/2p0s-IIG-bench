"""Dark Hex on a 3x3 board, as in OpenSpiel's `dark_hex`."""

from typing import override

import jax
import jax.numpy as jnp

from nashbench.games import _phantom
from nashbench.games import hex


class DarkHex3(_phantom.PhantomGame):
    """Dark Hex 3.

    Seat 0 (black) moves first and connects the top and bottom rows; seat 1
    (white) connects the left and right columns.
    """

    observation_shape = (164,)

    @override
    def _wins(self, stones, seat):
        return hex.wins(stones, seat)

    @override
    def _encode_view(self, view):
        # OpenSpiel's cell states, offset by 4: 3 white, 4 empty, 5 black.
        cell_state = jnp.where(view < 0, 4, 5 - 2 * view)
        return jax.nn.one_hot(cell_state, 9).ravel()
