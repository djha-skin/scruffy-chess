"""Independent python-chess UCI smoke. Run with the local GPU wrapper path."""
import re, sys, time
import chess, chess.engine
engine = chess.engine.SimpleEngine.popen_uci(["bash",sys.argv[1]],timeout=60)
def trial(board, limit, label):
    start=time.monotonic()
    result=engine.play(board,limit,info=chess.engine.INFO_ALL)
    elapsed=time.monotonic()-start
    assert result.move in board.legal_moves,(label,result)
    info=result.info
    print(label, "move",result.move,"time",round(elapsed,3),"nodes",info.get("nodes"),info.get("string"), flush=True)
    return result,elapsed
try:
    board=chess.Board()
    first,t1=trial(board,chess.engine.Limit(nodes=64),"cold")
    second,t2=trial(board,chess.engine.Limit(nodes=64),"cached")
    assert first.move==second.move and second.info.get("nodes")==64
    assert "neural 0 cache 64" in second.info.get("string",""),second.info
    board.push(first.move)
    _,t=trial(board,chess.engine.Limit(time=.01),"clock fallback")
    assert t<1.0
    _,t=trial(board,chess.engine.Limit(time=2.0),"short clock")
    assert t<2.2
    _,t=trial(board,chess.engine.Limit(time=8.0),"partial batch clock")
    assert t<8.2
    start=time.monotonic()
    with engine.analysis(board,chess.engine.Limit(),info=chess.engine.INFO_ALL) as analysis:
        time.sleep(.6)
        analysis.stop()
        best=analysis.wait().move
    assert best in board.legal_moves
    print("asynchronous stop",best,"time",round(time.monotonic()-start,3),flush=True)
    engine.ping()
finally:
    engine.quit()
