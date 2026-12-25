# Native rules verification

The engine now uses Queen's in-process legal move layer through the pinned
OCICL package. Its simple upstream material heuristic and optional evaluator
are not used. Scruffy supplies its own current-position draw policy, exact
history identity, and board feature extraction.

Verified through Roswell/SBCL:

- Standard initial-position perft depth 4: 197281.
- Kiwipete perft depth 3: 97862.
- Legal and pinned en passant, all promotion choices, two knights versus king
  not an automatic draw, one knight versus king draw, current-position
  repetition, fifty-move draw and checkmate precedence.
- BPTT finite differences, actual learning, inherited weights, historical
  innovations/crossover and game cap regression tests still pass.

A temporary independent differential harness, outside the project and not
required at runtime, compared 494 complete positions and 14,521 legal child
states, using seeded random game trajectories plus explicit castling,
promotion, pinned en-passant, material, halfmove and repetition sequences.
Legal moves, terminal results, side-to-move normalized features and raw
material counts matched exactly. Native history mutation is confined to
actual moves; speculative child states count their prospective occurrence
without inserting it into history.

## Matched deterministic speed and restart check

Personal laptop, same logical CPU 7 and nice 15, seed 77, population 4,
8 generations, cap 100, same eight-game benchmark every four generations.
The original adapter-based pilot finished in 11.43 seconds, 11.36 CPU
seconds (10.88 user + 0.48 system), 101912 KiB peak process RSS. Native
Common Lisp finished in 3.24 seconds, 3.22 CPU seconds (2.82 user + 0.40
system), 126896 KiB peak process RSS. Native was approximately 3.53x faster
elapsed for this specific end-to-end test; native includes the Queen/OCICL
startup overhead and original peak RSS does not include aggregate adapter
memory. Both produced the exact same final model population, champion,
PRNG state, and innovation history, with identical W/D/L/cap and 43.75%
held-out score. Native interrupted 4+4 generation resume reproduced the
same eight-generation checkpoint state exactly. Wall-clock statistics and
additional final-benchmark log entries are intentionally excluded from
the equality test.

The actual native worker under a 192 MiB high / 256 MiB maximum cgroup,
zero-swap and one-CPU quota completed a 10-second smoke budget normally
(39 generations, 12.10 seconds including final benchmark, 99.7 MiB cgroup
peak, zero swap). It produced an intact checkpoint.
