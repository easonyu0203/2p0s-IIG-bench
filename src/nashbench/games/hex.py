"""Hex on a 3x3 board, as in OpenSpiel's `hex`."""

import dataclasses
from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from nashbench import core

NUM_CELLS = 9


@core.pytree_dataclass
class HexState(core.GameState):
    """State of Hex.

    Attributes:
        board: `[9]` int32 seat owning each cell, or -1 if empty.
        history: `[9]` int32 cells played so far by both seats, then -1s.
    """

    board: jax.Array
    history: jax.Array


class Hex3(core.Game[HexState]):
    """Hex 3, a game of perfect information.

    Seat 0 (black) moves first and connects the top and bottom rows; seat 1
    (white) connects the left and right columns. As in Tic-Tac-Toe, an
    observation has the board and the moves in order.
    """

    num_actions = NUM_CELLS
    observation_shape = (110,)

    def __init__(self):
        """Tabulates the winning boards."""
        stones = (np.arange(2**NUM_CELLS)[:, None] >> np.arange(NUM_CELLS)) & 1
        stones = stones.astype(bool).reshape(-1, 3, 3)
        # Whether a seat wins, by seat and by its stones as a bitmask.
        self._win_table = np.stack([wins(stones, s) for s in range(2)])

    @override
    def initial_states(self):
        # No chance events: a single initial state.
        states = HexState(
            current_seat=jnp.zeros(1, jnp.int32),
            done=jnp.zeros(1, bool),
            board=jnp.full((1, NUM_CELLS), -1, jnp.int32),
            history=jnp.full((1, NUM_CELLS), -1, jnp.int32),
        )
        return states, np.ones(1)

    @override
    def apply_action(self, state, action):
        seat = state.current_seat
        cells = jnp.arange(NUM_CELLS)
        board = jnp.where(cells == action, seat, state.board)
        turn = (state.history >= 0).sum()
        return dataclasses.replace(
            state,
            current_seat=1 - seat,
            done=self._has_won(board, seat),  # A full board has a winner.
            board=board,
            history=jnp.where(cells == turn, action, state.history),
        )

    @override
    def observe(self, state, seat):
        # OpenSpiel's cell states: 0 black (seat 0), 1 white (seat 1), 2 empty.
        cell_state = jnp.where(state.board < 0, 2, state.board)
        return jnp.concatenate(
            [
                jax.nn.one_hot(seat, 2),
                jax.nn.one_hot(cell_state, 3).T.ravel(),
                jax.nn.one_hot(state.history, NUM_CELLS).ravel(),
            ]
        )

    @override
    def legal_action_mask(self, state, seat):
        del seat  # Both seats see the board.
        return state.board < 0

    @override
    def returns(self, state):
        won = jnp.stack(
            [self._has_won(state.board, 0), self._has_won(state.board, 1)]
        ).astype(jnp.float32)
        return won - won[::-1]

    def _has_won(self, board, seat):
        """Returns whether `seat` has won on `board`."""
        stones = jnp.where(board == seat, 1 << jnp.arange(NUM_CELLS), 0).sum()
        return jnp.asarray(self._win_table)[seat, stones]


def wins(stones: np.ndarray, seat: int) -> np.ndarray:
    """Returns whether `seat` wins with `stones`, `[..., 3, 3]` bool."""
    # Transposing preserves hex adjacency and swaps the two directions.
    if seat == 1:
        stones = stones.swapaxes(-1, -2)
    reached = stones & (np.arange(3) == 0)[:, None]
    for _ in range(NUM_CELLS):
        reached = stones & (reached | _neighbors(reached))
    return reached[..., -1, :].any(-1)


def _neighbors(cells: np.ndarray) -> np.ndarray:
    """Returns the cells adjacent to any of `cells`, `[..., 3, 3]` bool."""
    # Cell (r, c) neighbors (r-1, c), (r-1, c+1), (r, c-1), (r, c+1),
    # (r+1, c-1), and (r+1, c).
    p = np.pad(cells, [(0, 0)] * (cells.ndim - 2) + [(1, 1), (1, 1)])
    return (
        p[..., :-2, 1:-1]
        | p[..., :-2, 2:]
        | p[..., 1:-1, :-2]
        | p[..., 1:-1, 2:]
        | p[..., 2:, :-2]
        | p[..., 2:, 1:-1]
    )
