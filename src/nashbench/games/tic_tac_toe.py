"""Tic-Tac-Toe, as in OpenSpiel's `tic_tac_toe`."""

import dataclasses
from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from nashbench import core
from nashbench.games import _board

NUM_CELLS = 9
_LINES = np.array(
    [
        *([0, 1, 2], [3, 4, 5], [6, 7, 8]),
        *([0, 3, 6], [1, 4, 7], [2, 5, 8]),
        *([0, 4, 8], [2, 4, 6]),
    ]
)


@core.pytree_dataclass
class TicTacToeState(_board.BoardState):
    """State of Tic-Tac-Toe.

    Attributes:
        board: `[9]` int32 seat owning each cell, or -1 if empty.
        history: `[9]` int32 cells played so far by both seats, then -1s.
    """

    board: jax.Array
    history: jax.Array


class TicTacToe(_board.BoardGame[TicTacToeState]):
    """Tic-Tac-Toe. Seat 0 plays x and moves first."""

    num_actions = NUM_CELLS

    def __init__(self, board_only: bool = False):
        """Creates the game.

        Args:
            board_only: Whether observations leave out the order of moves.
        """
        super().__init__(NUM_CELLS, NUM_CELLS, NUM_CELLS, board_only)

    @override
    def initial_states(self):
        # No chance events: a single initial state.
        states = TicTacToeState(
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
            done=self._has_won(board, seat) | (board >= 0).all(),
            board=board,
            history=jnp.where(cells == turn, action, state.history),
        )

    @override
    def _cell_state(self, state, seat):
        del seat  # The encoding is absolute.
        # 0 empty, 1 o (seat 1), 2 x (seat 0).
        return jnp.where(state.board < 0, 0, 2 - state.board)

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
        """Returns whether `seat` has a line on `board`."""
        return (board[_LINES] == seat).all(-1).any()
