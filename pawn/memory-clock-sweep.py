"""Measure move choices under a fixed device arena and wall-clock budget.
Reference Stockfish scoring is deliberately a later, independent step.
One fixture per source/phase/color stratum, chosen before searches.
"""
import argparse, collections, json, pathlib, random, shlex, time
import chess, chess.engine

p=argparse.ArgumentParser()
p.add_argument("--engine-command", required=True)
p.add_argument("--manifest", required=True)
p.add_argument("--results", required=True)
p.add_argument("--label", required=True)
p.add_argument("--seconds", type=float, default=20)
p.add_argument("--batches", type=int, nargs="+", default=[16,32,64,128])
p.add_argument("--board-ms", type=int, default=34)
p.add_argument("--overhead-ms", type=int, default=300)
a=p.parse_args()
records=json.loads(pathlib.Path(a.manifest).read_text())["fixtures"]
groups=collections.defaultdict(list)
for r in records: groups[r["source"],r["phase"],r["color"]].append(r)
selected=[min(v,key=lambda r:r["game_id"]) for _,v in sorted(groups.items())]
path=pathlib.Path(a.results)
done={(r["game_id"],r["batch"]) for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
with chess.engine.SimpleEngine.popen_uci(shlex.split(a.engine_command),timeout=100) as engine, path.open("a") as out:
    engine.configure({"Visits":100000,"BoardTimeMs":a.board_ms,"BatchOverheadMs":a.overhead_ms})
    for idx,fixture in enumerate(selected):
        b=chess.Board()
        for u in fixture["moves_from_start"]: b.push_uci(u)
        assert b.fen()==fixture["fen"]
        order=[0]+list(a.batches)
        random.Random(20261231+idx).shuffle(order)
        for batch in order:
            if (fixture["game_id"],batch) in done: continue
            engine.configure({"BatchSize":batch or 1})
            start=time.monotonic()
            r=engine.play(b, chess.engine.Limit(time=a.seconds) if batch else chess.engine.Limit(nodes=1),
                          game=object(),info=chess.engine.INFO_ALL)
            elapsed=time.monotonic()-start
            assert r.move in b.legal_moves
            d={k:fixture[k] for k in ("game_id","fen","phase","color","source")}
            d.update(model=a.label,batch=batch,move=r.move.uci(),seconds=elapsed,nodes=r.info.get("nodes",0),max_depth=r.info.get("depth",0),info=r.info.get("string",""))
            out.write(json.dumps(d)+"\n");out.flush()
            print(json.dumps(d),flush=True)
