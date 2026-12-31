# Scruffy v1: Raspberry Pi-first Leela-style chess engine

Daniel's December 30, 2026 roadmap supersedes the earlier
small-RNN/search-first experiments. The prior public main and research
branches remain available and unchanged.

## Architecture
- Native Common Lisp chess logic and standalone
  [LispLighter](https://github.com/djha-skin/lisplighter) for tensor
  primitives, model execution and hardware backends.
- 64 square tokens, attention encoder, policy (1,858 move logits),
  WDL value and optional moves-left heads; Leela-style PUCT/MCTS.
- Initial **~128M trainable parameter** target. Use the installed 82.58M
  Leela network as a *local inference parity reference*, not as a
  redistributed asset or as the new model's training result.
- Train or distill the own 128M-parameter model only after reference
  representation, policy index and numerical parity are tested.
- No 128-board batch search in v1: focus on accurate reference inference
  and efficient single-position activation, then optimize progressively.

## Correctness gates
1. Read local network graph, tensors and shape metadata without
   copying all weights during graph inspection.
2. Native Lisp forward pass versus independent LC0/ONNX reference,
   including policy index ordering, value/WDL, and both board colors.
3. Compare zero-opponent-reply move accuracy on frozen game-disjoint
   fixtures; never conflate static accuracy and search accuracy.
4. Add policy-guided MCTS with exact legal terminal/repetition handling,
   deterministic tests, UCI integration, and hardware-neutral reference.
5. Profile globally on Pi; optimize expensive stages with parity,
   careful numerical testing and fixed-clock strength gates. Keep weights
   and intermediate activations on-device; investigate register tiling,
   prefetching, fusion and measured precision formats. Do not claim a
   synthetic ALU throughput is a model forward-pass throughput.
6. Once a strong and efficient baseline exists, explore smaller networks,
   batched boards, new architectures and selective search.

No prior experiment or production bot is replaced by this research.
Weights, generated inputs and local benchmark caches are excluded
from commits. The engine remains work in progress.

## Proposed 128M architecture

The decoded 15-layer reference contains 82,577,242 FLOAT initializer
elements, of which each encoder contributes 5,278,723. Keep the 512
embedding width, 8 heads and Smolgen geometry, expand to 24 encoder
layers, and reduce the feed-forward width from 1024 to 960 (64-aligned).
Estimated 128,511,349 FLOAT elements, including minor fixed constants.
This configuration is a design target, not a trained checkpoint.

## Numerical reference and profiling

The complete reference ONNX graph runs through LispLighter's own
Common Lisp 17-operator reference runtime, with optional FP32 CBLAS or
Vulkan matrix backends. The two deterministic synthetic inputs match
independent ONNX Runtime policy logits to ~7e-6, WDL to ~2e-6. These inputs
are numerical conformance tests, not legal-chess strength tests.
Legal-board history encoding, policy indexing and MCTS are separate
correctness gates.

```sh
python leela/generate-reference.py model.onnx runs/reference
# Ensure ASDF can find LispLighter and its OCICL dependencies.
sbcl --script leela/forward-bench.lisp model.onnx runs/reference cpu
sbcl --script leela/forward-bench.lisp model.onnx runs/reference vulkan /path/to/liblisplighter_vulkan.so
```

Vulkan presently offloads every MatMul; other operations and intermediate
storage retain CPU reference semantics. Profile full activation, then
move more operations and buffers on-device as measured.

### First real Pi baseline and optimization

With Seirawan stopped after its game, the quiet Pi 4 (500MHz V3D, one
host core) executed the exact 82.58M reference in 15.61/15.47 seconds.
Timestamp instrumentation: 804 SGEMM calls across two activations,
514 workspace hits, setup 1.81s, copies in/out 1.16s, submit/wait 21.05s,
actual GPU shader time 20.76s. Three projection shapes
(64×512×512, 64×512×1024, 64×1024×512) account for ~75% of the shader time.

LispLighter's optional native VideoCore VI QPU GEMM uses the reviewed
MIT upstream register-tiled SGEMM kernel with a persistent DRM buffer.
Hybrid QPU/Vulkan reference full forward: 8.24/8.08s (repeat of embedded
package 8.28/8.02s), same numerical output errors, no thermal
throttling. Each fixture has 402 matrix products; 335 direct QPU,
67 Vulkan fallback. Mean activation 8.16s, versus 15.54s (47% lower).

Build the optional QPU bridge in LispLighter and run the hybrid profiler:

```sh
export QPU_LIBRARY=/path/to/lisplighter/qpu-backend/liblisplighter_qpu.so
sbcl --script leela/forward-bench.lisp model.onnx runs/reference qpu /path/to/liblisplighter_vulkan.so
```

This is still a synthetic numerical forward test, not a released chess
engine, and it uses the local 82M reference, not a trained 128M model.

A zero-padding schedule for skinny (1–16 row) matrices reuses the
same verified QPU microkernel across eight column partitions. It reduces
the full graph to 5.72/5.60s, including 2.08/2.12s in matrix calls, and
keeps 381 of the 402 matrix products in the direct QPU backend.
Compiler-validated small-row Vulkan shader alternatives were slower
(10.48/10.35s), so they were rejected.

Specialized typed CPU broadcasting/transposes/layernorm then reduced
full activation further to **3.05/2.91s** (mean 2.98s, 5.2x faster than
quiet Vulkan baseline); Add 1.66/1.55s to 0.068/0.064s, matrix time
2.11/2.10s remains the bottleneck. Identical reference errors, no thermal
throttling. Reprofile the direct QPU compute/copy path next.

The next hardware-counter profile showed approximately 85% of the
matrix routine spent waiting for GPU execution. Packing input A into
contiguous 16-row panels reduced measured texture-cache misses from
209M to 29M; CPU preparation alone consumed the savings. With a
bounded 128 MiB explicit immutable-weight cache, the combination
reliably improved the full graph: three interleaved two-fixture runs
averaged 2.467s (cold 2.605s, warm 2.329s) versus 2.842s for the
instrumented original. The integrated production-mode opt-in measured
2.600/2.316s, matching all reference outputs with unchanged error.
78 cache hits saved 368.4 MB of uploads across two fixtures; no thermal
throttling. This remains the 82.58M reference, not the planned 128M net.

Activate the opt-in mode with the new LispLighter QPU library:

```sh
export QPU_RESIDENT_MIB=128
unset QPU_KERNEL  # use the matching reviewed embedded kernel
sbcl --script leela/forward-bench.lisp model.onnx runs/reference qpu /path/to/liblisplighter_vulkan.so
```

Set `QPU_RESIDENT_MIB=0` (default) to retain the previous backend. The
resident cache is safe only for immutable inference initializers.

Typed FP32 Softmax and an explicit real-valued LayerNormalization
reciprocal standard deviation eliminate generic boxed arithmetic.
Softmax fell from about 0.132s to 0.016–0.040s; LayerNormalization
from 0.256–0.336s to 0.012–0.040s. Two complete runs measured
2.180/2.040s and 2.148/2.032s (mean 2.100s) using resident QPU,
with unchanged numerical reference errors, no throttling.

The last remaining material CPU layout cost was the `(0 2 3 1)`
transpose: 0.372s across thirty actual operations on two fixtures.
Recognizing contiguous axis rotations as a single typed matrix
transpose reduced total Transpose time from about 0.20s per activation
to 0.020–0.028s. Two final complete runs measured 2.000/1.840s and
1.960/1.844s (mean 1.911s, 8.13x faster than the original 15.54s quiet
Pi Vulkan baseline). All reference output errors remain identical.
Matrix calls now comprise approximately 85% of activation time;
further significant gains require improving native GPU computation.
