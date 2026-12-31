"""Local standard-clock test: GPU Scruffy vs a UCI sparring partner.
Python-chess handles validation and records PGN; all inference remains Lisp/GPU.
"""
import argparse, json, os, pathlib, shlex, time
import chess, chess.engine, chess.pgn
p=argparse.ArgumentParser()
p.add_argument("--scruffy",required=True)
opp=p.add_mutually_exclusive_group(required=True)
opp.add_argument("--opponent",help="Local UCI binary, pinned to cores 2,3")
opp.add_argument("--opponent-command",help="Shell-quoted argv for a UCI bridge; no shell execution")
p.add_argument("--ponder",action="store_true",help="Allow both engines to ponder")
p.add_argument("--batch-size",type=int,default=128)
p.add_argument("--pgn",required=True);p.add_argument("--state",required=True)
p.add_argument("--base",type=float,default=900);p.add_argument("--increment",type=float,default=15)
p.add_argument("--visits",type=int,default=729);p.add_argument("--max-plies",type=int,default=300)
p.add_argument("--scruffy-color",choices=["white","black"],default="white")
a=p.parse_args(); sc=chess.WHITE if a.scruffy_color=="white" else chess.BLACK
board=chess.Board(); game=chess.pgn.Game(); node=game
game.headers["Event"]="Scruffy GPU local classical demonstration";game.headers["TimeControl"]=f"{int(a.base)}+{int(a.increment)}"
game.headers["White"]="Scruffy Pawn GPU" if sc else "Seirawan v0.23"
game.headers["Black"]="Seirawan v0.23" if sc else "Scruffy Pawn GPU"
game.headers["Date"]=time.strftime("%Y.%m.%d");game.headers["Result"]="*"
clock={chess.WHITE:a.base,chess.BLACK:a.base}; stats=[];start=time.monotonic()
pgn=pathlib.Path(a.pgn); state=pathlib.Path(a.state)
def atomic_write(path,data):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(data);os.replace(tmp,path)
def save(status,reason=""):
    atomic_write(pgn,str(game)+"\n")
    atomic_write(state,json.dumps({"status":status,"reason":reason,"result":game.headers["Result"],"plies":len(stats),"clock":{"white":clock[True],"black":clock[False]},"elapsed":time.monotonic()-start,"moves":stats},indent=2))
save("starting")
engines={}
try:
    engines[sc]=chess.engine.SimpleEngine.popen_uci(["bash",a.scruffy],timeout=90)
    engines[not sc]=chess.engine.SimpleEngine.popen_uci(shlex.split(a.opponent_command) if a.opponent_command else ["taskset","-c","2,3",a.opponent],timeout=90)
    engines[sc].configure({"Visits":a.visits,"BatchSize":a.batch_size})
    if "Threads" in engines[not sc].options:
        engines[not sc].configure({"Threads":min(2,engines[not sc].options["Threads"].max)})
    save("playing")
    while not board.is_game_over(claim_draw=True) and len(stats)<a.max_plies:
        turn=board.turn; lim=chess.engine.Limit(white_clock=clock[True],black_clock=clock[False],white_inc=a.increment,black_inc=a.increment)
        begin=time.monotonic()
        result=engines[turn].play(board,lim,game=game,info=chess.engine.INFO_ALL,ponder=a.ponder)
        elapsed=time.monotonic()-begin
        clock[turn]-=elapsed
        if clock[turn]<0:
            game.headers["Result"]="0-1" if turn else "1-0"
            save("finished","flag");break
        if result.move not in board.legal_moves:
            raise RuntimeError(f"Illegal or missing move: {result.move}")
        clock[turn]+=a.increment
        entry={"ply":len(stats)+1,"engine":"scruffy" if turn==sc else "seirawan","move":board.san(result.move),"uci":result.move.uci(),"seconds":elapsed,"remaining":clock[turn],"nodes":result.info.get("nodes"),"ponder":result.ponder.uci() if result.ponder else None,"info":result.info.get("string","")}
        board.push(result.move); node=node.add_variation(result.move); node.set_clock(clock[turn])
        stats.append(entry);save("playing")
        print(json.dumps(entry),flush=True)
    if game.headers["Result"]=="*":
        outcome=board.outcome(claim_draw=True)
        if outcome: game.headers["Result"]=outcome.result();save("finished",outcome.termination.name)
        else: save("capped","max plies")
except BaseException as exc:
    save("error",str(exc));raise
finally:
    for engine in engines.values():
        try:engine.quit()
        except Exception:engine.close()
