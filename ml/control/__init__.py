"""Square-control experiment: predict attack and future-control grids from piece placement.

Pipeline, run with `python -m ml.control <command>`:

1. `label` (`labeling`): sample PGN positions and save Stockfish continuations (`dataset`).
2. `expand` (`expand`): optionally grow a dataset with new games, keeping its split.
3. `train` (`training`): replay each continuation into target grids (`targets`) and fit the model (`model`).
4. `demo` (`demo`): print a checkpoint's grids for one position.
"""
