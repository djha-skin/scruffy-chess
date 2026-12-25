# Scruffy Chess: structured pilot (stage 3)

Independent all-Common-Lisp chess experimentation. Roswell, SBCL, ASDF and
OCICL with pinned Queen (MIT) provide native chess rules. This variant does
not resume older raw-input models. All previous checkpoints remain valid for
their own earlier source versions.

```sh
ocicl install
./run.ros --test
./run.ros --population 4 --seed 77 --generations 10 --max-plies 160 --checkpoint runs/hybrid.sexp
./run.ros --population 4 --seed 77 --generations 10 --max-plies 160 --checkpoint runs/fixed.sexp --conventional
```

## Structured starting architecture

64 inputs: four quadrant counts plus total count for each relative-color/
piece plane, normalized by eight; four castling-right flags. The board is
already canonicalized relative to side to move. This makes coarse material,
development and placement available without a hardcoded evaluator; the
network learns the actual relative value of each group. It loses exact
square resolution and intentionally omits en passant as a model input
(the native chess rules still enforce it). Four dense recurrent tanh
hidden units feed a scalar tanh output after three synchronous iterations.
State resets at each position, as in the earlier project. 281 weights
(256 input, 16 recurrent hidden, four output recurrent, five biases)
start identically in all four members and in each matched pair. Hybrid
mutations can alter this architecture (24 nodes/512 edges are safety
caps, not optimization targets); conventional keeps the structure fixed.
Both use the same three-step BPTT and terminal outcome targets. No move
labels or Stockfish evaluations are used.

## Matched protocol

For each member and generation, two games (one as each color) use a seed-
derived schedule of fixed opponents (random legal move, material+central
occupancy, material+pawn advancement) and openings/endgames; tie-breaking
random seed is identical across arms. Actual trajectories differ as
trained models diverge. Each model updates on its own true outcome
positions; capped games don't train. Each arm starts with four clones.
Conventional BPTT keeps its four trajectories without mutations or
reproduction; hybrid BPTT additionally evolves via population selection,
crossover, topology mutations and adaptive niches. The candidate for
development selection is the best within-generation game scorer, after
that generation's weight training, identically for both arms.

The repeated 16-game development set uses distinct starting positions
and frozen material-only opponent. Best checkpoint preserved separately
(selection by score with caps as half-points, ties favor fewer caps).
The 24-game audit set uses new distinct starting positions and is not
evaluated until normal completion. Audit initial founder vs archived
development champion, not used for selection. Fixed seed, two colors,
same frozen material baseline. Small samples and one-ply search do not
establish Elo. Report actual game counts, score/caps, elapsed and CPU time.
Prior results cannot be directly compared because encoding, architecture
and training-opponent protocol changed.

## Three matched pairs, three cores

```sh
./launch-structured.sh scruffy-structured runs/paired-structured 4500
./monitor.ros runs/paired-structured
```

Each logical CPU 3/4/5 runs one seed pair sequentially, 75 minutes each.
Alternating treatment order for seed 101 reduces order confounding; actual
CPU times recorded. Six logical model arms, three active services. Nice
15, 192 MiB memory high, 256 MiB hard cap, no swap, CPU quota 100%. CPU0–2
and CPU6–7 untouched. No prior checkpoint modifications. New checkpoints
format 4, exact restart with same mode/seed/interval. The full checkpoint
includes PRNG and selected archive; `checkpoint-best.sexp` is the model
artifact, not a restart. All run outputs remain local.

Earlier verification and methodology docs remain historical.
