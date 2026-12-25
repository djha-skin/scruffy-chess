"""Narrow python-chess rules adapter. No model, search, or learning here."""
import chess
import sys

def state(board):
    # Perspective normalize side to move, mirror the rank for Black.
    turn = 1 if board.turn else -1
    feats = []
    for sq, piece in board.piece_map().items():
        relative = 0 if piece.color == board.turn else 1
        loc = sq if board.turn else chess.square_mirror(sq)
        feats.append((relative * 6 + piece.piece_type - 1) * 64 + loc)
    for i, color in enumerate([board.turn, not board.turn]):
        if board.has_kingside_castling_rights(color): feats.append(768 + i * 2)
        if board.has_queenside_castling_rights(color): feats.append(769 + i * 2)
    if board.has_legal_en_passant():
        feats.append(772 + chess.square_file(board.ep_square))
    outcome = board.outcome(claim_draw=False)
    # Explicit policy: claim immediately when position itself is claimable.
    # A claim which depends on a future intended move is not modeled.
    if outcome:
        terminal = 0 if outcome.winner is None else 1 if outcome.winner else -1
    elif board.is_fifty_moves() or board.is_repetition(3):
        terminal = 0
    else:
        terminal = None
    # Used solely by the frozen benchmark, never the learned network.
    values = [0, 1, 3, 3, 5, 9, 0]
    mat = sum(values[p.piece_type] * (1 if p.color else -1)
              for p in board.piece_map().values())
    return f"({turn} {'nil' if terminal is None else terminal} {mat} ({' '.join(map(str, sorted(feats))) }))"

def main():
    b = chess.Board()
    for line in sys.stdin:
        cmd, _, arg = line.rstrip("\n").partition(" ")
        try:
            if cmd == "start":
                b = chess.Board()
                for m in arg.split(): b.push_uci(m)
                print("ok", flush=True)
            elif cmd == "fen":
                b = chess.Board(arg)
                if not b.is_valid(): raise ValueError("invalid FEN")
                print("ok", flush=True)
            elif cmd == "snapshot":
                current = state(b)
                options = []
                for m in sorted(list(b.legal_moves), key=lambda m: m.uci()):
                    b.push(m)
                    options.append(f'("{m.uci()}" {state(b)})')
                    b.pop()
                print(f"({current} ({' '.join(options)}))", flush=True)
            elif cmd == "play":
                b.push_uci(arg)
                print("ok", flush=True)
            elif cmd == "quit":
                print("ok", flush=True)
                return
            else:
                raise ValueError("bad command")
        except Exception as e:
            print(f'(error "{type(e).__name__}")', flush=True)

if __name__ == "__main__":
    main()
