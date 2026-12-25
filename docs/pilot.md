# First pilot, 2026-12-24

Historical experiment recorded before the all-Common-Lisp native rules port; the old adapter is no longer part of the current source tree.
Personal laptop, SBCL 2.6.2 under Roswell. Single CPU core (taskset), nice 10,
Python adapter python-chess 1.999/chess 1.11.2. Seed 77, population 4,
8 generations, 100-ply cap, fixed color-paired 8-game benchmark every four
generations. Both experiments began from identical initial genomes.

| Run | Initial held-out score | Final held-out W/D/L/cap | Final score | Wall time | Peak process RSS |
|---|---:|---:|---:|---:|---:|
| Lamarckian | 25% | 1/1/2/4 | 43.75% | 11.67 s | 101544 KiB |
| Evolution-only | 25% | 1/0/5/2 | 25% | 12.45 s | 101412 KiB |

Hybrid training: 32 population games (14 decisive, 7 draws, 11 caps), 725
actual supervised position updates. Elite changed from 1 node to 2 with 50
genes; maximum population size 3 neurons. The score includes half-points for
caps; it is not Elo, and four capped games in the eight-game test make this
statistically very weak. The test is evidence that the mechanism runs and
learns, **not** evidence of a reliable strength advantage.

An interrupted/restarted 4+4 generation run matched the continuous eight
generations exactly in PRNG state, innovations, all population parameters,
and champion (wall-clock metrics and extra final benchmark log entries
excluded). Compare checkpoints with:

```sh
./verify-resume.ros runs/pilot-lamarckian.sexp runs/resume-check.sexp
```

Both result checkpoints are local and ignored by Git. No server account,
public push or overnight job was created.
