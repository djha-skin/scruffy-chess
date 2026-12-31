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
