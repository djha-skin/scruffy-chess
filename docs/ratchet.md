# Stage-2 continuation: adaptive diversity and development checkpoint ratchet

The previous native stage completed with six independent arms (seeds 77,
101 and 203, hybrid/weight-evolution-only). Its final last models are
preserved. It was not an archive of all best historical models, so the
continuation cannot recover an earlier best. Each new arm copies the
stage-1 final format-2 checkpoint read-only, records its SHA-256 locally,
and migrates it to a new format-3 checkpoint. The exact old RNG,
population, generation, and innovation history are carried forward.

Both treatments make two matched design changes: an adaptive niche threshold
(initially 0.35, multiplied by 0.9 for too few niches or 1.1 for too many,
clamped [0.01, 0.65]), and an offspring reservation for each non-elite
niche. In a six-member population the target is 2–3 niches. The global
elite stays protected; remaining slots still use matched within-niche
tournament/crossover and mutation. There is no reward for network size or
new nodes. Evolution-only still receives zero BPTT updates.

A development archive retains the best observed model among the migrated
baseline and fixed 50-generation boundaries. The previous 16-game set is
now explicitly **development data**, not an independent test. Rank by
score (real wins 1, losses 0, draws and caps 0.5); ties use fewer caps, then
keep the earlier archive. Training and reproduction never see this score.
Off-grid end-of-run evaluation of the last champion is reporting only;
the archive selection sequence therefore does not depend on where a
process is paused. The atomically written full restart checkpoint embeds
the best model; a separate checkpoint-best.sexp is rebuilt from it on
resume, so a partial best-file update cannot lose the selected model.

A locked audit-v1 set contains 12 distinct standard-chess openings or
endgames not used in either self-play or the 16-game development benchmark,
both colors against the same frozen material-only baseline (24 games,
200-ply cap, fixed seed 9119). At normal final completion only, evaluate
the migrated last model and the selected archived model against this
fresh set. Do not use those test outcomes for selection or tune on them.
The audit is exploratory with a small number of games; neither a high
development score nor audit result establishes Elo. Report caps, true
draws, per-seed paired scores, and baseline-to-archive audit changes.
If the audit is used to choose the next training direction, it becomes
development information and a new locked audit is needed.

Verified through the actual Roswell/SBCL entrypoint:
- All native rule, perft, BPTT, inheritance, ratchet tie-break and adaptive
  threshold tests pass.
- With interval 3, a fresh 5+3 generation interrupted run exactly matches
  the full 8-generation state, including RNG, population, champion,
  innovation history, archive model and adaptive threshold. Separate best
  model artifacts matched byte-for-byte.
- Migrating an actual stage-1 arm from generation 18,232 through 18,240
  preserved both the original source and immutable local copy SHA-256,
  retaining the initial archive at its 28.125% development score.
- A disposable toy opening exercised final-audit persistence without
  evaluating any real audit-v1 models. The true 24-game audit set remains
  unevaluated until the continuation's normal completion.
