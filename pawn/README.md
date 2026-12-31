# Pawn reference and 128-slot policy search
This is an experimental Common Lisp port of the pretrained 942,057-parameter
[Pawn](https://github.com/d3xvn/pawn) chess transformer, pinned at
`c93ffef83e51498d5139d794e66a58f93e3e614d` (MIT, see UPSTREAM-LICENSE).
Checkpoint SHA256:
`330720d3a321d8572cc6a805634c88c74c4cfb7fa348c944172b60c9a516f16e`.
No weights are included in this repository.

Run the offline FP32 converter/reference (NumPy) against the published
checkpoint and config:
```sh
python3 pawn/reference.py /path/to/pawn-1m.safetensors /path/to/pack
```
The converter expands stored BF16 exactly to FP32. The original MLX runtime
uses BF16 in its transformer body, so this is an independent numerical
FP32 interpretation, not a claim of MLX bit-for-bit parity.

Run the native Lisp model with the configured OCICL/ASDF dependencies and
an optional LP64 CBLAS shared library:
```sh
LISPLIGHTER_ASD=/path/to/lisplighter/lisplighter.asd \
  OPENBLAS_NUM_THREADS=2 sbcl --script pawn/bench.lisp /path/to/pack /path/to/libopenblas.so 384
```
Use `lisp` for the portable reference SGEMM instead of CBLAS. The bench
validates FEN orientation, exact terminals, legal promotions (retain all
four, splitting the shared policy index), full reservation accounting,
model output parity at batch sizes 1/8/32/128, and an actual search.

The engine uses PUCT selection from the policy priors and backed-up
value head, not naive fixed-width beam search. Virtual losses reserve
distinct pending leaves. A single root may have fewer than 128 legal
children: the pipeline starts with the root and small early batches,
then fills all 128 slots when there are sufficient available leaves.
Terminal leaves cost no neural activation. Threefold, fifty-move,
insufficient material and checkmate/stalemate are handled by the
existing native Queen rules and search history. No tree transpositions,
game deployment or training are implemented yet.

Laptop CPU reference (two BLAS threads, actual checkpoint):
`BATCH 1=0.010s, 8=0.077s, 32=0.397s, 128=1.451s`. Largest policy
logit error <0.000045, value logit error <0.000006. The 384-node
search used batches (1,20,128,128,107), selected e2e4, and took 4.288s.
These synthetic numerical and one-position search timings are not a
strength measurement.

## Raspberry Pi 4 pipeline
The optional QPU device uses the reviewed LispLighter resident kernel;
large flattened linear layers share padded immutable weights in a bounded
16 MiB cache. Small per-head attention and other operators currently run
on CPU. Four independently evaluated microbatches overlap CPU work with
the GPU's serialized device context, while preserving the original
128-position search batch and output ordering. GPU access has its own
mutex; CPU fallback does not wait for that mutex.

Recommended measured Pi configuration (two CPU cores; one BLAS thread
per worker; four 32-board microbatches for a full 128-slot batch):
```sh
export QPU_LIBRARY=/path/to/lisplighter/qpu-backend/liblisplighter_qpu.so
export PAWN_PIPELINE_WORKERS=4 OPENBLAS_NUM_THREADS=1 QPU_MIN_MACS=10000000
sbcl --script pawn/bench.lisp /path/to/pack /path/to/libopenblas.so 384
```
Set workers to 1 for the original synchronous evaluation. Omit
`QPU_LIBRARY` for the CPU comparator. These are compute/inference
benchmarks, not strength measurements. Results on the same Pi, with
the same eight repeated fixture boards and starting-position PUCT:

| Configuration | 128 boards | 384 visits |
|---|---:|---:|
| Initial CPU, two BLAS threads | 5.384s | 16.376s |
| Initial GPU hybrid, synchronous | 7.984s | 23.680s |
| Typed CPU, two BLAS threads | 4.440s | 13.664s |
| Typed GPU hybrid, synchronous | 7.212s | 21.232s |
| Two overlapping workers, 2M MAC threshold | 4.456s | 14.052s |
| Two overlapping workers, 10M threshold | 4.040s | 12.576s |
| Four overlapping workers, 2M threshold | 3.560s | 11.188s |
| Four overlapping workers, 10M threshold | 3.196s | 10.496s |
| Best hybrid replication | 3.200s | 11.524s |
| CPU only, four workers, single-thread BLAS | 2.868s | 9.500s |

All runs passed exact encoding, legal search and terminal checks,
filled batches (1,20,128,128,107), chose e2e4, and showed no throttling.
The best hybrid's complete 128-board policy/value logit max error
was 2.29e-5/1.76e-6 against the independent FP32 reference.
The four-worker CPU comparator remains faster than the hybrid, but the
GPU pipeline is a useful basis for full device-resident inference.

### Current GPU bottlenecks
Scoped instrumentation of the best four-worker hybrid, 128 GPU
dispatches for 128 boards, measured:

| Native QPU routine | Seconds |
|---|---:|
| Submit/wait for computation | 2.2046 |
| Output readback | 0.6635 |
| A input packing | 0.1281 |
| Other preparation | 0.1090 |
| Submission syscall | 0.0201 |

Total 3.1253s in the serialized QPU routine (instrumented overall
3.404s includes output verification). A/B/C shape dispatches were
2048×96×320, 2048×96×128, 2048×96×384, 2048×192×128,
32 of each. QKV and MLP expansion together took 63% of GPU wait time.
Padded outputs total approximately 252 MB per full batch. Useful
6.04 GMAC / 2.205s wait = 5.48 GFLOPS of useful computation, well
below the 32 GFLOPS theoretical FP32 arithmetic peak. The remaining
CPU work includes attention, softmax, SwiGLU and RMS normalization.
A GPU-only path should keep intermediate tensors resident, implement
or fuse those remaining operations on-device, and improve the
matrix arithmetic throughput; it should not merely dispatch every
small operation over the host interface.

## Fully GPU-resident experimental evaluator

The separate `scruffy-pawn/resident` ASDF system builds the full inference
graph using LispLighter's `resident-vulkan` backend. The CPU encodes legal
board tokens, records GPU commands and runs PUCT; all neural tensor
arithmetic happens on the GPU. No intermediate host reads or writes. The
reference Vulkan-only path runs without direct QPU interop; the faster
Pi-specific path shares the same arena with the verified QPU kernels.

After building LispLighter's resident Vulkan backend, run:

```sh
export LISPLIGHTER_ASD=/path/to/lisplighter/lisplighter.asd
export SHARED_QPU=1 NORM_ROW=1 FAST_LAYOUT=1 BATCH_QPU=1 FUSED_LAYOUT=1
export RESIDENT_SEARCH=384
sbcl --script pawn/resident-bench.lisp /path/to/pack \
  /path/to/lisplighter/resident-vulkan/libresident_vulkan.so \
  /path/to/lisplighter/resident-vulkan/shaders 1 8 32 128
```

Unset the optimization flags for the conservative Vulkan-only baseline;
the individual options are separable profiling experiments. With shared
QPU and the fused layout, an even batch uses packed input directly from
RMSNorm and SwiGLU, batched QK/AV, and consumes padded QPU results without
unpacking before residual additions. The benchmark splits an odd partial
frontier into the even portion plus one tail, preserving exact slot order.

| GPU-resident configuration | 128 boards |
|---|---:|
| Initial Vulkan-only | 32.551s |
| Shared direct-QPU linears | 15.564s |
| Short-row normalization | 10.112s |
| Specialized packing/layout | 9.720s |
| Overwrite-only direct QPU | 9.112s |
| Batched QPU attention | 7.396s |
| Fused packed layouts | 6.004s |
| Integrated repeat | 6.028s |

Integrated full 384-visit resident PUCT: 19.716s, 384 actual neural
evaluations, batches (1,20,128,128,107), e2e4; legal root unchanged.
All full checkpoint results match independent FP32 reference (maximum
policy/value logit errors 3.82e-5 / 3.82e-6), no throttling.
The hybrid is still faster at 3.20s per 128, so this is advancement in
GPU architecture, not a claim that GPU now beats the CPU. Further work:
improve QPU useful arithmetic rate and remove remaining redundant tensor
operations. Slow first experiments in fused attention and alternate
Vulkan GEMMs remain disabled in the measured recommended configuration.

Set `NARROW_PADDING=1` with the adaptive grid backend to round immutable
linear weights to 16 rather than 64 columns when the grid supports them.
The 128-board fully GPU-resident benchmark improved to 5.808/5.816/5.816 s;
384-visit search 19.296s, same e2e4, batches, independent parity and no
throttling. More aggressive row partition grids measured 5.952 and 6.220s,
so the original-first adaptive selection is retained.

The later shared QPU backend handles 8192-row full-batch linear
projections directly and prefetches the next A/B pair before consuming
the current pair. With the same narrow-padding fused graph,
128-board forward is now **4.984s** (25.68 boards/s), and the actual
384-visit root search took 16.516s, same batches and e2e4. Independent
FP32 reference errors and thermal checks unchanged. These are still
fully GPU-resident latencies, not a CPU/GPU hybrid. The previous best
hybrid and CPU-only paths remain faster; the project is intentionally
investigating the GPU.

Using the improved GPU row reduction/layout shader and selecting a
contiguous residual add when the direct result has no padding, the
resident 128-board batch takes 4.388s (29.17 boards/s). The same 384-visit
search takes 15.212s, e2e4 and the same batch occupancy, independent
reference parity (3.53e-5 maximum policy logit difference) and no throttle.

### Classical-clock UCI demonstration
`pawn/uci.lisp` loads the exported Pawn model and GPU-resident arena
once, with a 729-visit default and 128 slots. UCI clocks reuse the
Seirawan v0.23 two-clock geometric allocation (matched-clock half-life
20 moves, surplus half-life 15); a conservative estimated batch duration
shrinks the last frontier and preserves an explicit clock margin.
Cooperative stop is checked between GPU submissions; an in-flight
GPU submission cannot be interrupted. The bounded exact 66-byte model
input cache operates across moves and coalesces duplicate inputs,
without merging search nodes or repetition/terminal state. Entries are
invalidated on new game or model change. No CPU tensor inference.
A 729-visit starting-position benchmark measured 20.312s, move e2e4.
Independent `uci-smoke.py` verifies legal UCI moves, identical cached
64-visit search (2.656s cold / 0.029s cached, zero additional activations),
tiny-clock fallback, 2s and 8s budgets, asynchronous stop.
`classical-match.py` runs an independent python-chess local match and
records clocks/PGN. Example: use a local GPU UCI wrapper supplying model
directory, library and shader path, and an installed UCI opponent.

### Pondering and equal-memory experiments

Enable UCI `Ponder` for standard `go ponder` / `ponderhit` behavior.
The engine predicts a reply from the searched tree and, on a hit,
continues that exact position's tree with a fresh own-clock budget.
On a miss only exact neural-cache entries survive. Ponder GPU batches
are bounded to 32 boards to limit handoff delay. `ponder-smoke.py`
checks both a hit and a miss through python-chess.

Use `BatchSize` to vary PUCT inference width independently of the
visit budget; `BoardTimeMs` and `BatchOverheadMs` specify conservative
admission estimates (calibrate for each model and device).
The `SCRUFFY_GPU_MIB` and `SCRUFFY_MAX_BATCH` environment variables
bound the resident arena and model-supported batch capacity. Defaults
remain 128 MiB / 128 boards. `memory-clock-sweep.py` freezes one
position per source/phase/color stratum, clears cache between trials,
records one policy-only choice and fixed-wall-clock choices across
batch widths, and leaves independently calculated reference scoring
to a separate step.

`classical-match.py --ponder --opponent-command '<UCI bridge argv>'`
allows a UCI opponent on a separate host without coupling networking
to any tensor or search API. No shell expansion is performed.

### Pawn-5M and a fixed GPU-memory comparison

The second supported checkpoint is [Pawn-5M](https://huggingface.co/onesnzeros-lab/pawn-5m),
from [onesnzeros-lab/pawn](https://github.com/onesnzeros-lab/pawn), source
commit `7f19d68`. The model and source are MIT-licensed; the derivative's
LICENSE is identical to our included UPSTREAM-LICENSE. The exact tested
`pawn5m_best.safetensors` SHA256 is
`1600be41c90345bd875d4f525813b15159cd507d4a07909aa67b7dccac268c2d`.
No pretrained weights are committed.

Pawn-5M has 4,959,671 parameters: twelve 192-wide blocks, six 32-wide
attention heads, a learned per-square 192→6 geometric attention-bias
projection, 24 shared GAB templates, learned 2D relative-position bias
and a three-logit win/draw/loss head. The policy is still the 4,096
from/to square matrix. The offline converter accepts exactly the two
reviewed configurations, and the native loader validates every tensor
shape. Search retains the same scalar-logit interface: raw WDL logits
map to the expected-score logit, so `2*sigmoid(logit)-1` yields
`P(win)-P(loss)`. Only the final value outputs need this adaptation.

Download the checkpoint and its matching JSON configuration to the same
directory; convert and test as above. For a reproducible equal-memory
hardware run:
```sh
export LISPLIGHTER_ASD=/path/to/lisplighter/lisplighter.asd
export SHARED_QPU=1 NORM_ROW=1 FAST_LAYOUT=1 BATCH_QPU=1 FUSED_LAYOUT=1 NARROW_PADDING=1
export SCRUFFY_GPU_MIB=75 PAWN_MAX_BATCH=56
python3 pawn/reference.py /path/to/pawn5m_best.safetensors /path/to/pack5m
sbcl --script pawn/resident-plan.lisp /path/to/pack5m 1 8 16 32 48 56
sbcl --script pawn/resident-bench.lisp /path/to/pack5m \
  /path/to/lisplighter/resident-vulkan/libresident_vulkan.so \
  /path/to/lisplighter/resident-vulkan/shaders 1 8 56
```
The planner executes the real allocator but mocks GPU calls with shape
and range checks; the GPU benchmark explicitly measures peak and
persistent allocation. The benchmark must be run on real hardware to
confirm numerical parity. For the 1M baseline set `PAWN_MAX_BATCH=128`
and use its original pack. Both use the same fixed 75 MiB arena.
The fast fused QPU layout uses four-board multiples for Pawn-5M
(six heads per board, kernel batch divisible by eight, maximum 512
attention-head matrices per dispatch); other sizes use the generic
resident path.

Measured on Raspberry Pi 4 (Dec 31 2026):
| Model | Boards | Time | Peak arena bytes | Policy max abs error |
|---|---:|---:|---:|---:|
| Pawn 0.94M | 128 | 3.236 s | 78,491,136 | 3.53e-5 |
| Pawn 4.96M | 1 | 0.304 s | 22,071,616 | 1.81e-5 |
| Pawn 4.96M | 8 | 1.192 s | 29,074,496 | 5.15e-5 |
| Pawn 4.96M | 56 | 7.260 s | 76,649,920 | 5.15e-5 |

The raw WDL maximum absolute error for Pawn-5M was 1.43e-6.
The GPU-free plan checked every batch size 1–128 for Pawn-1M
and 1–56 for Pawn-5M; all fit inside the shared 75 MiB budget.
These are inference measurements, not evidence of comparative chess
strength. Differences in training and architecture prevent attributing
any strength difference solely to parameter count.
