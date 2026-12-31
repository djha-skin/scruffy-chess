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
