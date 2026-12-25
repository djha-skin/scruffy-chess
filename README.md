# Scruffy Chess

An entirely **Common Lisp** self-play experiment, independent of Seirawan
System Bot. The latter is a tribute to the symbolic/hand-crafted ("neat")
chess tradition; Scruffy deliberately tries the opposite approach. It is
neither a fork of Seirawan nor a replacement for the live bot. It has no
Lichess account yet.

## Quick start

The project uses Roswell, SBCL, ASDF and OCICL. [Queen](https://github.com/mishoo/queen.lisp)
provides the in-process 0x88 board and legal move generator. Queen is pinned
at OCICL version `20260211-35fdf11` (upstream commit
`35fdf110939085aeb31ca3384999abbc127715e2`); the `ocicl.csv` lockfile pins the OCI
digest and dependencies. Queen is MIT licensed (Mihai Bazon, 2016). We do not
bundle the library or use its evaluator/search. The local OCICL package
directory is ignored by Git. Queen's upstream copyright and license statement
remain in its distributed README. No external process, foreign language
runtime, transformer, NumPy, or PyTorch is used by the chess engine.

With OCICL configured in Roswell's init as usual:
```sh
ocicl install
./run.ros --test
./run.ros --population 4 --generations 8 --max-plies 100 \
  --benchmark-every 4 --checkpoint runs/pilot.sexp
```

If you have not configured OCICL yet, consult its setup instructions before
using the lockfile. All learning logic uses Common Lisp arrays and explicit
gradients; Lisp-Stat may become useful when extracting shared hobbyist
learning modules. No trained weights, results or credentials are tracked.

## Design

- 780 binary inputs: piece identity and square (12 x 64), castling rights
  (4), and legal en-passant file (8). Black-to-move positions are mirrored and
  colors swapped relative to the moving side. The network does not see the
  material count, piece-square tables, search-engine labels, or a move policy.
- A sparse recurrent tanh graph starts with one output node, up to 48 random
  input edges, a recurrent edge, and bias. Three synchronous recurrent
  iterations reset hidden state on every position. This tests cyclic computation,
  not memory across game turns; evaluations are independent of search order.
- At each position a fixed one-ply search evaluates every legal move once.
  Real terminal wins/draws/losses override predicted value. This is a
  deliberately weak search budget, not an attempt to build a strong engine
  yet. The frozen benchmark uses the same one-ply budget and deterministic
  tie-breaking, but material-only evaluation.
- NEAT-inspired mutations perturb weights, add/delete edges, create recurrent
  connections and split edges with uniquely marked nodes. Historical split
  innovations and connection endpoint signatures align homologous genes for
  crossover. Adaptive topology-distance niches diversify reproduction, targeting two
  to three niches in the six-member population. A mutated descendant is
  reserved for every non-elite niche; the global elite is preserved.
  Crossover preserves the fitter parent's topology and samples homologous
  weights. This is a compact NEAT variant, not an exact reproduction of
  Stanley's original species and innovation-management algorithms.
- Each generation conducts a ring of self-play games against frozen population
  members, one White and one Black game per member. All games use pre-update
  parameters; then BPTT learns the actual final outcome, mapped to each
  side-to-move perspective, on the positions seen by that member.
  Truncated games provide no target. Genuine draws train toward zero.
  Inherited offspring receive updated parent weights. Reproduction uses only
  population game results; the separate development ratchet preserves
  verified candidates without feeding them back into breeding. A same-game-budget
  evolution-only control disables BPTT.
- A rotating curriculum mixes ordinary openings and legal simplified endgames,
  which provide occasional real terminal feedback despite very shallow search.
  The repeated development benchmark uses disjoint openings and endgames,
  color-swapped against frozen material-only play. Default: eight games; expanded: 16 with
  `--expanded-benchmark`. A cap is recorded separately from actual draws and
  gives half a point for the exploratory score. The repeated set is used to select the preserved model, so is development
  data, not an independent strength test. A separately locked fresh
  audit-v1 is evaluated only at normal completion when explicitly enabled.

Queen generates legal moves, including castling, promotion and en passant.
Scruffy explicitly records the actual game history with exact position keys
(piece placement, turn, castling rights and legally capturable EP target).
Candidate searches never modify that history. Threefold and fifty-move draws
are claimed when the current board qualifies; this also covers automatic
fivefold and seventy-five-move draws, with actual mate taking precedence.
The optional claim requiring a hypothetical intended move is not modeled.
The mating-material rule automatically draws kings, a single knight total,
or bishops all on one square color without other material, and not multiple
knights. The ply cap is not a genuine draw for training. The curated FEN
inputs are required to be valid standard chess positions, not arbitrary
untrusted input.

Verified native perft: 197,281 positions at start depth 4 and 97,862 at
Kiwipete depth 3; exact native vs independent oracle comparisons for 494
positions and 14,521 legal child states, including all encoded features,
outcomes, and history. See [verification notes](docs/native.md).

## Time-rich, compute-poor experiments

The experiment logs generations, outcomes (including caps), BPTT sample count,
loss, best within-population fitness, topology sizes, niches, and wall-clock
time. A complete checkpoint is atomically written after every generation and
at exit. It records population, last champion, innovation history, PRNG state,
adaptive niche threshold, migration baseline and development-best model.
A separate `checkpoint-best.sexp` holds the selected model only; this is
not a training restart file. Resume with the same population, cap, benchmark set and training
mode. The generation-boundary deadline and final benchmark may extend total
wall time slightly beyond the requested time.

```sh
./run.ros --population 6 --generations 1000000 --max-plies 200 \
  --expanded-benchmark --benchmark-every 50 --seconds 14400 \
  --checkpoint runs/hybrid.sexp
./run.ros --population 6 --generations 1000000 --max-plies 200 \
  --expanded-benchmark --benchmark-every 50 --seconds 14400 \
  --checkpoint runs/hybrid.sexp --resume
```

Run the comparable control with the same initial seed/options and
`--evolution-only`, using a distinct checkpoint. For approximately equal wall
time, give each arm identical `--seconds` and record actual CPU time/work.
For exact equal self-play games, use `--generations`. Training sample counts
can differ due to ended vs capped games.

### Paired overnight experiments

For an available eight-logical-core personal laptop, the optional launcher
starts three matched seed pairs concurrently, each on its own CPU (0–5).
Two logical CPUs stay free. Each arm has a 192 MiB memory-high threshold,
256 MiB hard cgroup memory limit, no swap, one core's CPU quota and low
priority. It refuses to start if less than 1.8 GiB memory is available. Each
arm uses the expanded 16-game paired benchmark, 200-ply cap, and its own
model, checkpoint, metrics, and status files. Seeds 77, 101, and 203 are shared
by both conditions; the only treatment change is BPTT. Actual CPU time and
peak process RSS are recorded on completion.

```sh
./start-paired.sh scruffy-native runs/paired-native 28800
./monitor.ros runs/paired-native
```

Normal exit occurs at a generation boundary plus final benchmark. The monitor
is Common Lisp and reads only this project's known unit status/results.
Create an empty `stop` file inside an exact arm directory only if intentionally
stopping that worker. This requests normal stop at the next completed
generation with a final benchmark, not a process kill. Check `status.tsv`
and `train.log` in each arm directory; the root `units.tsv` records matching
systemd user services. Complete metrics are logged, while checkpoint history
retains the last 256 generations to avoid unbounded rewriting.
All chess computation is local; there is no game-server traffic. Do not
contend with another three-core live engine on a four-core Pi.

### Continue a completed format-2 experiment

The previous arm checkpoints remain untouched. Pass the completed previous
run directory as a fourth launcher argument to migrate immutable copies
into new arm directories, preserving seed, RNG, innovation state, population,
and last model. This is a **new continuation variant** with adaptive diversity
and a development ratchet, not an extension of the old fixed-threshold
experiment under identical conditions. Both paired treatments use precisely
the same new selection rules. A four-hour continuation is:

```sh
./start-paired.sh scruffy-continue runs/paired-continue 14400 ../previous-project/runs/previous-run
./monitor.ros runs/paired-continue
```

The ratchet evaluates the initial migrated champion and then the last
within-population elite every fixed 50-generation boundary against the
same 16-game development set. It stores the higher score (capped outcomes
count half a point); ties prefer fewer caps, otherwise retain the earlier
model. Off-grid stop/resume snapshots remain diagnostic and are not extra
selection opportunities. Neither this ratchet nor the fresh audit changes
the evolving population. At normal completion only, the explicit
`--final-audit` option compares the immutable migrated baseline and chosen
development-best model against the same **24 fresh games** in audit-v1.
Those results are not used for model selection. An audit evaluated once is
not fresh for later decisions; no repeat final audit on the same checkpoint.
An interrupted stop does not expose the fresh audit.

See [ratchet methodology](docs/ratchet.md), including restart and migration
verification.

The original proof-of-concept [pilot report](docs/pilot.md) is preserved
for historical reference only. Its old runtime and dependency are no longer
part of the current project. Never compare raw expanded scores directly to
the initial eight-game pilot or imply a reliable strength gain from small
capped samples.

## Research precedents

- Stanley & Miikkulainen (2002), *Evolving Neural Networks through Augmenting
  Topologies*, [NEAT paper](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf).
- Chellapilla & Fogel, evolved checkers evaluation through population play
  ([paper](https://pubmed.ncbi.nlm.nih.gov/18252639/)).
- Baxter, Tridgell & Weaver, *KnightCap*, chess TD learning with minimax search
  ([paper](https://arxiv.org/abs/cs/9901002)).
- Ororbia et al., recurrent EXAMM and Lamarckian inheritance
  ([2019](https://arxiv.org/abs/1902.02390), [2020](https://arxiv.org/abs/2009.09644)).

None is claimed as the exact algorithm implemented here. Future work may
explore true recurrent state across branches, better search, topology
speciation, and extracting a standalone small-model Lisp library.
