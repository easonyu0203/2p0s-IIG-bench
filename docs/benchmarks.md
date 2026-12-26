# Game sizes

The following table reports the number of information sets, of both seats, and
of terminal histories of each game.

| Game | Information sets | Terminal histories |
| --- | ---: | ---: |
| [`kuhn_poker`](games/kuhn-poker.md) | 12 | 30 |
| [`leduc_poker`](games/leduc-poker.md) | 936 | 5,520 |
| [`goofspiel`](games/goofspiel.md) | 23,050,572 | 373,248,000 |
| [`liars_dice`](games/liars-dice.md) | 15,728,640 | 655,359,375 |
| [`oshi_zumo`](games/oshi-zumo.md) | 31,502,916 | 15,905,730 |
| [`tic_tac_toe`](games/tic-tac-toe.md) | 294,778 | 255,168 |
| [`hex3`](games/hex.md) | 290,890 | 257,760 |
| [`connect_three`](games/connect-three.md) | 3,351,977 | 3,409,240 |
| [`othello4`](games/othello.md) | 164,761 | 60,060 |
| [`phantom_ttt`](games/phantom-tic-tac-toe.md) | 5,990,669 | 9,829,101,024 |
| [`phantom_ttt_abrupt`](games/phantom-tic-tac-toe.md) | 23,310,269 | 13,578,403,440 |
| [`dark_hex3`](games/dark-hex.md) | 6,072,917 | 9,469,697,760 |
| [`dark_hex3_abrupt`](games/dark-hex.md) | 27,325,277 | 14,663,760,672 |
| [`universal_poker`](games/universal-poker.md) | 9,112,032 | 108,134,928 |
| [`battleship`](games/battleship.md) | 5,592,302 | 5,706,547,200 |
| [`blotto`](games/blotto.md) | 2 | 1,002,001 |

For how exact exploitability is computed, see [Evaluation](evaluation.md). To
measure evaluation times and simulation throughput on your GPU, see
[`benchmarks/`](../benchmarks/README.md).
