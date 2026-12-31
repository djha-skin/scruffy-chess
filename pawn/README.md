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

Optional Pi experiment: set `QPU_LIBRARY` to the tested LispLighter V3D
shared library and `QPU_MIN_MACS` (default 2,000,000). The flattened
linear layers share resident, padded weights within a bounded 16MiB
context. Small per-head attention and unsupported shapes stay on CPU;
compare against CPU-only with the same fixtures. This path initially
compile-checked on x86, pending real Pi tests.
