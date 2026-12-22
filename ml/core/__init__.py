"""Building blocks shared by the ml experiments.

- `encoding`: engine bitboards and python-chess boards to [12, 8, 8] piece planes
- `attacks`: exact per-square attack grids for both colors
- `model`: an MLP from piece planes to any number of board-sized grids
- `pgn`: sample distinct positions from PGN games
- `stockfish`: locate the bundled or installed Stockfish
- `splits`: deduplicate positions and split them by game
- `files`: atomic file output
- `cli`: argparse value validators
- `display`: print 8x8 grids with rank 8 at the top
"""
