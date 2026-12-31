#!/usr/bin/env python3
"""Validation-only ONNX Runtime oracle. Not used by Scruffy at runtime.
Usage: python generate-reference.py MODEL.ONNX OUTPUT_DIR
Install onnxruntime and numpy in a separate test environment."""
import pathlib, sys, time
import numpy as np
import onnxruntime as rt
model, output_dir = sys.argv[1:3]
p = pathlib.Path(output_dir)
p.mkdir(parents=True, exist_ok=True)
options = rt.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
session = rt.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
for i in range(2):
    x = (((np.arange(112 * 8 * 8, dtype=np.int64) * 17 + i * 13) % 23 - 11).astype(np.float32) / 11).reshape(1, 112, 8, 8)
    x.tofile(p / f"input-{i}.f32")
    start = time.monotonic()
    for h, z in zip(session.get_outputs(), session.run(None, {session.get_inputs()[0].name: x})):
        z.astype(np.float32).tofile(p / f"ref-{i}-{h.name.rsplit('/', 1)[-1]}.f32")
    print("fixture", i, time.monotonic() - start)
