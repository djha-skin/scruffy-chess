# ChessTransformer-9.24M pilot

A second family of 64-square transformers, alongside Pawn 0.94M and 4.96M.
The source/model is [azygoss/chess-transformer](https://github.com/azygoss/chess-transformer)
(MIT, copyright 2026 Berk (azygoss/azygod)), source commit
`cd54d444998cd2aac854fb2fca02792140ce1e92`.
[Model and config](https://huggingface.co/azygod/chess-transformer-9m)
safetensors SHA256:
`ec5afc8107f4b17784401c0c21d8857ce6aa3b6f5acc3e1aa1a16226571ce13b`.
Exactly 9,241,158 parameters.

## Correctness and engine interface

12 pre-RMS 256-wide transformer blocks, eight 32-wide attention heads,
640-wide SwiGLU. 2D rotary embedding on Q/K; RMS epsilon 1e-6.
Policy is 1,858 legal move geometries with distinct underpromotions.
The value head uses four learned pooling queries and returns W/D/L.
The existing expected-score-logit adapter preserves P(win)-P(loss).
An auxiliary CP prediction is verified on CPU but is not needed by PUCT.

The packer imports only the upstream canonical legal-move index and FEN
encoder, not the upstream model/runtime. Native search uses generic
model-policy-size and model-policy-index interfaces, preserving each
model's full policy and cache behavior. The fixture test checks eight
canonical board inputs, distinct legal move indices including promotions,
native raw policy and WDL and CP logits, and a short cached search.

```sh
PYTHONPATH=/path/to/upstream python3 pawn/chessformer-reference.py /path/to/model.safetensors /path/to/pack9m
LISPLIGHTER_ASD=/path/to/lisplighter/lisplighter.asd OPENBLAS_NUM_THREADS=1 \
  sbcl --script pawn/chessformer-test.lisp /path/to/pack9m /path/to/libopenblas.so
```

On one laptop core, batch8 native FP32 policy max error 1.24e-5, WDL
and expected-value max errors 1.43e-6, CP error 4.17e-7 relative to
independent NumPy reference; cached 8-visit PUCT selected legal e2e4.

## GPU implementation and fixed memory

Uses the existing shared arena, generic batch GEMM for RoPE (one
immutable 64×32×32 rotation bank), generic padding/broadcast/SwiGLU for
SiLU, and a new reusable row-wise gather primitive for 1,858 move logits.
No intermediate readback. Castling lookup and a piece embedding table
with the EP target marked as an extended token reuse the existing
embedding kernel. The device plan frees Q/K/V projection scratch once
the three canonical attention tensors are built and normalizes in place
where safe. WDL is adapted only after final readback.

```sh
sbcl --script pawn/chessformer-plan.lisp /path/to/pack9m 1 16 24 28 32 40 48
export SCRUFFY_GPU_MIB=75 SHARED_QPU=1 NORM_ROW=1 FAST_LAYOUT=1 BATCH_QPU=1 NARROW_PADDING=1
sbcl --script pawn/chessformer-resident-bench.lisp /path/to/pack9m /path/to/libresident_vulkan.so /path/to/shaders 1 8 48
```

Dry-run exact allocator plan (GPU calls substituted with shape/range
checks; no actual hardware executed yet) verifies all batch sizes 1–48
fit the same fixed 75 MiB arena used for Pawn. Persistent weight and
derived tensors: 35.638 MiB. Peak B16 48.642 MiB, B24 55.144,
B28 58.395, B32 61.646, B40 68.148, B48 74.650, B56 81.152.
Real Raspberry Pi 4 V3D 4.2.14.0 GPU validation passed with the 75 MiB arena.

| Boards | Wall time | Peak MiB | Maximum policy error |
|---:|---:|---:|---:|
| 1 | 0.404 s | 36.45 | 8.11e-6 |
| 8 | 1.940 s | 42.14 | 1.34e-5 |
| 48 | 10.428 s | 74.65 | 1.34e-5 |

Maximum raw WDL error 1.43e-6, adapted value error 2.86e-6, no hardware throttling.
Generic gather sentinel/duplicate/alias tests and Pawn-1M/5M resident numerical
checks passed. All three models selected legal moves in an eight-visit UCI smoke.
No weights are committed.

Run the same UCI frontend with the other family selected explicitly:

```sh
SCRUFFY_MODEL=chessformer SCRUFFY_GPU_MIB=75 SCRUFFY_MAX_BATCH=48 \
  sbcl --script pawn/uci.lisp /path/to/pack9m /path/to/libresident_vulkan.so /path/to/shaders
```

For timed searches set BoardTimeMs to about 240 and BatchOverheadMs to 250.
The default SCRUFFY_MODEL=pawn retains the earlier behavior. This architecture and training set differ from Pawn, so a
three-point experiment is a practical engineering comparison, not a
controlled causal estimate of parameter count alone.

A separate CPU software-model conformance run executed the exact
recorded resident graph, including 16-row packing, RoPE matrix
multiplication, gather and SwiGLU/SILU, with no GPU access:
`sbcl --script pawn/chessformer-emulate.lisp PACK BLAS-LIB`.
Versus the independent FP32 reference, batch1 policy/WDL max errors
were 9.30e-6/5.96e-8; batch8 1.53e-5/2.15e-6. This tests graph
arithmetic, not Vulkan shader or direct-QPU execution correctness.
