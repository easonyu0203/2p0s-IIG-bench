# Games

Each game replicates an OpenSpiel game, except that Othello has a smaller
board. Pass its name to `nashbench.make`. To load the OpenSpiel equivalent, pass the OpenSpiel game string to
`pyspiel.load_game`. For Goofspiel, Oshi-Zumo, and Blotto, whose seats move
at once, wrap it in `turn_based_simultaneous_game(game=...)`, because
nashbench [takes their moves in turn](../core-concepts.md#simultaneous-moves).

| Name | OpenSpiel game | Actions | Observation size |
| --- | --- | --- | --- |
| [`kuhn_poker`](kuhn-poker.md) | `kuhn_poker` | 2 | 11 |
| [`leduc_poker`](leduc-poker.md) | `leduc_poker` | 3 | 30 |
| [`goofspiel`](goofspiel.md) | `goofspiel(players=2,num_cards=6,imp_info=true)` | 6 | 136 |
| [`liars_dice`](liars-dice.md) | `liars_dice(numdice=2,dice_sides=5)` | 21 | 33 |
| [`oshi_zumo`](oshi-zumo.md) | `oshi_zumo(coins=13,min_bid=1)` | 14 | 403 |
| [`tic_tac_toe`](tic-tac-toe.md) | `tic_tac_toe` | 9 | 110 |
| [`hex3`](hex.md) | `hex(board_size=3,plain_obs_tensor=true)` | 9 | 110 |
| [`connect_three`](connect-three.md) | `connect_four(rows=4,columns=4,x_in_row=3)` | 4 | 114 |
| [`othello4`](othello.md) | None: `othello` has an 8x8 board | 17 | 242 |
| [`phantom_ttt`](phantom-tic-tac-toe.md) | `phantom_ttt` | 9 | 110 |
| [`phantom_ttt_abrupt`](phantom-tic-tac-toe.md) | `phantom_ttt(gameversion=abrupt)` | 9 | 110 |
| [`dark_hex3`](dark-hex.md) | `dark_hex` | 9 | 164 |
| [`dark_hex3_abrupt`](dark-hex.md) | `dark_hex(gameversion=adh)` | 9 | 164 |
| [`universal_poker`](universal-poker.md) | `universal_poker(betting=limit,numPlayers=2,numRounds=4,blind=1 1,raiseSize=2 2 4 4,firstPlayer=1 1 1 1,maxRaises=2 2 2 2,numSuits=4,numRanks=3,numHoleCards=1,numBoardCards=0 1 1 1)` | 3 | 164 |
| [`battleship`](battleship.md) | `battleship(board_height=6,board_width=6,ship_sizes=[2],ship_values=[1],num_shots=2,allow_repeated_shots=false)` | 108 | 89 |
| [`blotto`](blotto.md) | `blotto(coins=10,fields=5)` | 1,001 | 3 |

For the size of each game tree, see [Game sizes](../benchmarks.md).
