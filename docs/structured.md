# Stage 3 verification

Native rule/perft and BPTT finite-difference tests pass. A short matched
4-member, 5-generation run (40-ply cap, development interval 2) verified:
initial 281-weight model and game scheduling identical, first-generation
8 games identical (3 decisive, 2 draws, 3 capped, 171 plies, 25 gradient
updates, exactly identical mean loss), before hybrid breeding changes its
population. Each treatment's uninterrupted 5-generation run matched
3+2 off-grid restart exactly (including model, PRNG, archive and threshold),
with separate best artifact byte-identical. The short cap makes these
smoke results unsuitable for strength claims. The real 160-ply pilot
uses fresh development and audit positions. Audit not evaluated during
verification beyond position legality checks.
