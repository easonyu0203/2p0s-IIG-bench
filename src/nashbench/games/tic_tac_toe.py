"""Tic-Tac-Toe, as in OpenSpiel's `tic_tac_toe`."""

import dataclasses
from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from nashbench import core

NUM_CELLS = 9
_LINES = np.array(
    [
        *([0, 1, 2], [3, 4, 5], [6, 7, 8]),
        *([0, 3, 6], [1, 4, 7], [2, 5, 8]),
        *([0, 4, 8], [2, 4, 6]),
    ]
)


@core.pytree_dataclass
class TicTacToeState(core.GameState):
    """State of Tic-Tac-Toe.

    Attributes:
        board: `[9]` int32 seat owning each cell, or -1 if empty.
        history: `[9]` int32 cells played so far by both seats, then -1s.
    """

    board: jax.Array
    history: jax.Array


class TicTacToe(core.Game[TicTacToeState]):
    """Tic-Tac-Toe. Seat 0 plays x and moves first.

    A game of perfect information: the board is all a policy needs. An
    observation also has the moves in order, since exact exploitability
    needs observations with perfect recall.
    """

    num_actions = NUM_CELLS
    observation_shape = (110,)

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
    def observe(self, state, seat):
        # OpenSpiel has no information-state tensor. Its observation tensor,
        # the board, is followed by every move so far.
        # OpenSpiel's cell states: 0 empty, 1 o (seat 1), 2 x (seat 0).
        cell_state = jnp.where(state.board < 0, 0, 2 - state.board)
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
        """Returns whether `seat` has a line on `board`."""
        return (board[_LINES] == seat).all(-1).any()
