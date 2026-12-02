# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Khanhduy203/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Khanhduy203/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202

Solver approach (`main.ts`, Node stdlib only, deterministic — search is
budgeted by work, never by clock):

- Exact line solving via a block-automaton DP (forward/backward over
  reachable state ranges), giving forced cells and per-cell filled
  marginals over all consistent placements, weighted by per-cell odds.
- Small/high-density puzzles: queue propagation of forced cells, then
  DFS branching on the most uncertain cell.
- Large/density-~0.5 puzzles, where line solving alone forces almost
  nothing: belief propagation between row and column factors, then
  decimation of the most confident cells in batches with propagation
  and backtracking, restarting with different BP parameters on failure.
  A global work budget is shared across the set so every puzzle gets a
  first attempt before any gets a retry, keeping the whole set well
  inside the 60s wall.
