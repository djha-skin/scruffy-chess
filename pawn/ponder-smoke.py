"""Independent UCI hit/miss checks for persistent GPU pondering."""
import re,sys,time
import chess,chess.engine
b=chess.Board()
lim=chess.engine.Limit(white_clock=900,black_clock=900,white_inc=15,black_inc=15)
with chess.engine.SimpleEngine.popen_uci(["bash",sys.argv[1]],timeout=70) as e:
    e.configure({"Visits":200,"BatchSize":64})
    a=e.play(b,lim,ponder=True,info=chess.engine.INFO_ALL)
    assert a.move in b.legal_moves and a.ponder
    b.push(a.move); assert a.ponder in b.legal_moves; b.push(a.ponder)
    time.sleep(3)
    a=e.play(b,lim,ponder=True,info=chess.engine.INFO_ALL)
    m=re.search(r"ponder-reused (\d+)",a.info["string"])
    assert a.move in b.legal_moves and m and int(m[1])>0
    print("hit:",a.move,a.info,flush=True)
    b.push(a.move); b.push(next(m for m in b.legal_moves if m!=a.ponder))
    time.sleep(2)
    a=e.play(b,chess.engine.Limit(time=2),ponder=False,info=chess.engine.INFO_ALL)
    assert a.move in b.legal_moves and "ponder-reused 0" in a.info["string"]
    print("miss:",a.move,a.info,flush=True)
    e.ping()
