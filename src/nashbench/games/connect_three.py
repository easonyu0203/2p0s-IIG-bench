"""Connect Three on a 4x4 board, as in OpenSpiel's `connect_four`."""

import dataclasses
from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from nashbench import core
from nashbench.games import _board

SIZE = 4
NUM_CELLS = SIZE**2
# Every line of three cells, as steps along rows, columns, and diagonals.
_LINES = np.array(
    [
        [SIZE * (r + i * dr) + c + i * dc for i in range(3)]
        for r, c in np.ndindex(SIZE, SIZE)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
        if r + 2 * dr < SIZE and 0 <= c + 2 * dc < SIZE
    ]
)


@core.pytree_dataclass
class ConnectThreeState(_board.BoardState):
    """State of Connect Three.

    Attributes:
        board: `[16]` int32 seat owning each cell, row by row from the bottom,
            or -1 if empty.
        history: `[16]` int32 columns played so far by both seats, then -1s.
    """

    board: jax.Array
    history: jax.Array


class ConnectThree(_board.BoardGame[ConnectThreeState]):
    """Connect Three, a game of perfect information. Seat 0 moves first."""

    num_actions = SIZE

    def __init__(self, board_only: bool = False):
        """Creates the game.

        Args:
            board_only: Whether observations leave out the order of moves.
        """
        super().__init__(NUM_CELLS, NUM_CELLS, SIZE, board_only)

    @override
    def initial_states(self):
        # No chance events: a single initial state.
        states = ConnectThreeState(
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
        # A stone falls on top of the stones in its column.
        in_column = cells % SIZE == action
        height = (in_column & (state.board >= 0)).sum()
        cell = in_column & (cells // SIZE == height)
        board = jnp.where(cell, seat, state.board)
        turn = (state.history >= 0).sum()
        return dataclasses.replace(
            state,
            current_seat=1 - seat,
            done=self._has_won(board, seat) | (board >= 0).all(),
            board=board,
            history=jnp.where(cells == turn, action, state.history),
        )

    @override
    def _cell_state(self, state, seat):
        del seat  # The encoding is absolute.
        # 0 x (seat 0), 1 o (seat 1), 2 empty.
        return jnp.where(state.board < 0, 2, state.board)

    @override
    def legal_action_mask(self, state, seat):
        del seat  # Both seats see the board.
        return state.board[-SIZE:] < 0

    @override
    def returns(self, state):
        won = jnp.stack(
            [self._has_won(state.board, 0), self._has_won(state.board, 1)]
        ).astype(jnp.float32)
        return won - won[::-1]

    def _has_won(self, board, seat):
        """Returns whether `seat` has a line on `board`."""
        return (board[_LINES] == seat).all(-1).any()
