# Scruffy Chess

A tiny **Common Lisp self-play experiment**, independent of Seirawan System Bot.
The latter is a tribute to the symbolic/hand-crafted ("neat") chess tradition;
this project deliberately tries the opposite approach. It is neither a fork of
Seirawan nor a replacement for the live bot. It does not have a Lichess account.

## Quick start

The project uses Roswell, SBCL and ASDF, compatible with the standard OCICL
runtime configured by Daniel's Roswell init. It currently has **zero external
Lisp dependencies**: UIOP ships with ASDF and the tiny network uses ordinary Lisp
arrays. Lisp-Stat could become useful when the learning modules are extracted
into a larger common library. No transformer, NumPy or PyTorch is involved.
Only the narrow board-rules adapter needs Python. Install the locked adapter in
a local environment:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.ros --test
.venv/bin/python -m unittest test_rules
./run.ros --population 4 --generations 8 --max-plies 100 \
  --benchmark-every 4 --checkpoint runs/pilot.sexp
```

To use an existing Python installation with the pinned chess library, set
`SCRUFFY_PYTHON=/path/to/python`. Roswell executes the Common Lisp training entry
point; no separate Python learner is running. The adapter only supplies legal
moves, terminal results, and raw board encodings in a persistent subprocess.

## Design

- 780 binary inputs: piece identity and square (12 x 64), castling rights
  (4), and legal en-passant file (8). Black-to-move positions are mirrored and
  colors swapped relative to the moving side. The network does not see the
  material count, piece-square tables, search-engine labels, or a move policy.
- A sparse recurrent tanh graph starts with one output node, up to 48 random
  input edges, a recurrent edge and bias. Three synchronous recurrent
  iterations reset hidden state on every position. This tests cyclic computation,
  not memory across game turns; it is deterministic independent of search order.
- At each chess position a fixed one-ply search evaluates every legal move
  once. Actual terminal wins/draws/losses override predicted value. This is a
  deliberately weak search budget, not an attempt to build a strong chess engine
  yet. The frozen benchmark also uses one ply, material-only evaluation and
  the same deterministic tie-breaking mechanism.
- The NEAT-inspired mutation scheme perturbs weights, adds/deletes edges,
  creates recurrent connections and splits edges with uniquely marked nodes.
  Historical split innovations and connection endpoint signatures align
  homologous genes for crossover. Simple topology-distance niches diversify
  reproduction. Crossover preserves the fitter parent's topology and samples
  homologous weights. This is a compact NEAT variant, not a reproduction of
  Stanley's original species and innovation-management implementation.
- Each generation conducts a ring of self-play games against frozen population
  members, one White and one Black game per member. All games use pre-update
  parameters; then BPTT learns the actual final outcome, mapped to each
  side-to-move perspective, on the positions seen by that member.
  Truncated games provide no target. Genuine draws train toward zero.
  Inherited offspring receive updated parent weights. Selection uses only
  population game results, never benchmark results. A same-game-budget
  evolution-only control disables BPTT.
- A rotating curriculum mixes ordinary openings and legal simplified endgames,
  which provide occasional real terminal feedback despite the very shallow
  search. The independent **fixed benchmark** uses three unseen openings and
  one unseen endgame, each played with colors swapped against frozen
  material-only play. A cap is recorded separately from actual draws and gives
  half a point for the exploratory score. Repeatedly reporting these same
  positions means they are development holdouts, not a forever-untouched
  scientific test set: reserve a new locked test set before serious claims.

The board adapter uses python-chess's terminal rules and also claims draws
when the **current** board qualifies for threefold or fifty-move repetition.
The optional claim based on a hypothetical intended move is not modeled.
The ply cap is not treated as a genuine chess draw for training.

## Time-rich, compute-poor experiments

The experiment logs generations, outcomes (including caps), BPTT sample count,
loss, best within-population fitness, topology sizes, niches, and wall-clock
time. A complete checkpoint is atomically written after every generation and
at exit. It records population, champion, innovation history, PRNG state and
metrics. Resume with the same population, cap and training mode:

```sh
./run.ros --population 6 --generations 1000000 --max-plies 160 \
  --benchmark-every 25 --seconds 14400 --checkpoint runs/hybrid.sexp
./run.ros --population 6 --generations 1000000 --max-plies 160 \
  --benchmark-every 25 --seconds 14400 --checkpoint runs/hybrid.sexp --resume
```

The time limit is checked **between generations**. A final benchmark is run
after the limit, so actual duration may exceed it by one generation and one
benchmark. Run the comparable control with the same initial seed and options
and `--evolution-only`, using a distinct checkpoint. For equal wall-clock
comparison give each run the same `--seconds` and execute sequentially on the
same hardware/core with similar system load; for exact equal self-play games,
use `--generations`. The number of training sample updates may differ due to
ended vs capped games.

Example single-core command (adjust CPU id to suit the machine):
```sh
taskset -c 0 nice -n 10 ./run.ros --population 6 --generations 1000000 \
  --max-plies 160 --benchmark-every 25 --seconds 14400 \
  --checkpoint runs/hybrid.sexp >runs/hybrid.log 2>&1
```
Create the runs directory first with `mkdir -p runs`. The pilot uses ~100 MiB
peak single-process RSS, plus the lightweight adapter; allow ~256 MiB process
group budget. Do not contend with the three-core live Seirawan engine on the
four-core Pi. Local tests and experiments have no external game-server traffic.

See [pilot results](docs/pilot.md).

## Research precedents

- Stanley & Miikkulainen (2002), *Evolving Neural Networks through Augmenting
  Topologies*, [NEAT paper](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf).
- Chellapilla & Fogel, evolved checkers evaluation through population play
  ([paper](https://pubmed.ncbi.nlm.nih.gov/18252639/)).
- Baxter, Tridgell & Weaver, *KnightCap*, chess TD learning with minimax search
  ([paper](https://arxiv.org/abs/cs/9901002)).
- Ororbia et al., recurrent EXAMM and Lamarckian inheritance
  ([2019](https://arxiv.org/abs/1902.02390), [2020](https://arxiv.org/abs/2009.09644)).

None is claimed as the exact algorithm implemented here. Further research
could explore true recurrent state across branches, better search, topology
speciation, and extracting a standalone small-model Lisp library. The rule
adapter depends on the separately licensed GPL python-chess package; revisit
the project licensing before public distribution.

### Sequential overnight pair

`overnight.sh` runs the two arms in separate directories, with identical
seed, population 6, 200-ply cap, one CPU and low priority, each for the chosen
wall time. The independently monitored status file is atomically updated,
checkpoints are saved per generation, and complete metrics are in the two logs.
The checkpoint's metric history retains the last 256 generations to avoid
rewriting a growing history for hours. Nothing is launched on the Pi.

From the project on a personal Linux computer with user systemd/cgroup support:
```sh
systemd-run --user --unit=scruffy-chess-overnight \
  --property=MemoryHigh=256M --property=MemoryMax=384M \
  --property=CPUQuota=100% --property=Nice=15 \
  --working-directory="$PWD" \
  "$PWD/overnight.sh" "$PWD/runs/overnight" 14400
```
The directory must not exist. Normal completion is at a generation boundary
plus final benchmark, not a hard process kill. External interruptions preserve
the last fully written generation, but are not equivalent to normal completion.
Run both arms on the same laptop, sequentially; the run is near 8 hours total.

### Three paired seeds on six logical CPUs

For an available eight-logical-core personal laptop, the optional launcher
starts **three matched seed pairs** concurrently, each on its own CPU (0–5).
The two remaining logical CPUs stay free. Each arm has a 192 MiB memory-high
threshold, 256 MiB hard cgroup RAM limit, no swap, one core's CPU quota and low
priority. It refuses to start if less than 1.8 GiB memory is available. Each
arm uses the expanded frozen 16-game color-paired benchmark, 200-ply cap,
and its own model, checkpoint, metrics and status files. Seeds 77, 101, 203
are shared across both conditions; the only treatment change is BPTT.
Actual measured CPU time and peak process RSS are recorded on completion.
```sh
./start-paired.sh scruffy-night runs/paired-night 28800
```
A manually created empty `stop` file inside an arm directory requests normal
stop at the next generation boundary, plus the final benchmark. It does not
kill a process directly. Use that path only when intending to stop that arm.
Check `status.tsv` and `train.log` inside each directory, and the top-level
`units.tsv` for corresponding service names. All workers are bounded by
individual elapsed wall time; the final benchmark/generation can exceed the
limit briefly. All six are fully local, with no network calls once the pinned
rules adapter is installed.

The expanded benchmark is not the exact eight-game set used in the first
pilot report. Use the same set and seed pairs across treatments; never compare
raw expanded scores directly to the earlier pilot. A later untouched final
test is still needed before any strength claim.
