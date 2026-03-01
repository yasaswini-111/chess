import os
import sys

# Ensure the project root is in sys.path to allow "import backend.xxx"
# when running this script directly from the backend directory.
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from flask import Flask, request, jsonify
from flask_cors import CORS
import chess

from backend.greedy_ai import greedy_cpu_move, evaluate_board
from backend.minimax_wrapper import minimax_cpu_move
from backend.alphabeta_wrapper import alphabeta_cpu_move, tt, history
from backend.backtracking_variants import (
    is_mate_in_n, find_all_mate_paths, find_winning_captures, 
    get_material_balance, get_strictly_legal_moves, daa_orchestrator, 
    hybrid_search_memo, find_best_center_sequence
)

app = Flask(__name__)
CORS(app)

# ==============================
# GLOBAL GAME STATE
# ==============================
board = chess.Board()

# Default CPU strategy
CPU_STRATEGY = "alphabeta"  # greedy | minimax | alphabeta
CPU_DEPTH = 2               # used for minimax / alphabeta

# ==============================
# ROUTES
# ==============================

@app.route("/set-strategy", methods=["POST"])
def set_strategy():
    """
    Set CPU algorithm from UI
    """
    global CPU_STRATEGY, CPU_DEPTH

    data = request.get_json()
    CPU_STRATEGY = data.get("strategy", "alphabeta")
    CPU_DEPTH = int(data.get("depth", 3))
    
    # Cap depth to avoid excessive search time
    if CPU_DEPTH > 5:
        CPU_DEPTH = 5

    return jsonify({
        "status": "Strategy updated",
        "strategy": CPU_STRATEGY,
        "depth": CPU_DEPTH
    })


@app.route("/reset", methods=["POST"])
def reset_game():
    global board
    board = chess.Board()

    # Clear AI caches from previous game
    tt.table.clear()
    hybrid_search_memo.clear()
    history.table = [[0 for _ in range(64)] for _ in range(64)]

    return jsonify({
        "status": "Game reset",
        "fen": board.fen()
    })


import logging
import time

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("chess_debug.log"),
        logging.StreamHandler()
    ],
    force=True
)

@app.route("/move", methods=["POST"])
def play_move():
    global board
    start_time = time.time()
    
    data = request.get_json()
    logging.info(f"Received /move request. Data: {data}")

    if data is None or "move" not in data:
        logging.error("Invalid request: No move data")
        return jsonify({"error": "Invalid request"}), 400

    # ==============================
    # USER MOVE
    # ==============================
    try:
        user_move = chess.Move.from_uci(data["move"])
        if user_move not in board.legal_moves:
            logging.warning(f"Illegal move attempted: {data['move']}")
            return jsonify({"error": f"Illegal move: {data['move']}"}), 400
        board.push(user_move)
        logging.info(f"User move processed. New FEN: {board.fen()}")
    except (ValueError, Exception) as e:
        logging.error(f"Invalid move format: {e}", exc_info=True)
        return jsonify({"error": f"Invalid move format: {str(e)}"}), 400

    eval_score = evaluate_board(board)

    if board.is_game_over():
        logging.info("Game Over after user move.")
        return jsonify({
            "game_over": True,
            "result": board.result(),
            "fen": board.fen(),
            "score": eval_score
        })

    # ==============================
    # CPU MOVE (CORE LOGIC)
    # ==============================
    try:
        logging.info(f"Starting CPU search. Strategy: {CPU_STRATEGY}, Depth: {CPU_DEPTH}")
        
        if CPU_STRATEGY == "greedy":
            cpu_move, cpu_insight = daa_orchestrator(board, CPU_DEPTH, greedy_cpu_move)

        elif CPU_STRATEGY == "minimax":
            cpu_move, cpu_insight = daa_orchestrator(board, CPU_DEPTH, minimax_cpu_move)

        else:  # alphabeta (default)
            cpu_move, cpu_insight = daa_orchestrator(board, CPU_DEPTH, alphabeta_cpu_move)
            
    except Exception as e:
        logging.error(f"CPU AI Crash ({CPU_STRATEGY}): {e}", exc_info=True)
        print(f"CPU AI error ({CPU_STRATEGY}): {e}, falling back to greedy")
        cpu_move = greedy_cpu_move(board)
        cpu_insight = "Fallback: Greedy Algorithm due to search error."

    if cpu_move is None:
        logging.warning("CPU returned None! Falling back to random legal move.")
        print(f"[DEBUG] {CPU_STRATEGY} returned None, falling back to first legal move")
        try:
            cpu_move = next(iter(board.legal_moves))
        except StopIteration:
            # Check if game is actually over
            if board.is_game_over():
                 logging.info("Game Over (Stalemate/Checkmate) detected during fallback.")
                 return jsonify({
                    "game_over": True,
                    "result": board.result(),
                    "fen": board.fen(),
                    "score": evaluate_board(board)
                })
        
        # Last resort: pick the first legal move if available
        try:
            cpu_move = next(iter(board.legal_moves))
        except StopIteration:
            # Still no moves? Treat as stalemate or draw
            logging.info("No legal moves available for CPU. Returning result.")
            return jsonify({
                "game_over": True,
                "result": "1/2-1/2", # Assume stalemate
                "fen": board.fen(),
                "score": evaluate_board(board)
            })

    board.push(cpu_move)
    elapsed = time.time() - start_time
    logging.info(f"CPU Move committed: {cpu_move.uci()}. Time taken: {elapsed:.2f}s. New FEN: {board.fen()}")

    eval_score = evaluate_board(board)

    return jsonify({
        "cpu_move": cpu_move.uci(),
        "fen": board.fen(),
        "score": eval_score,
        "player_advantage": max(0, -eval_score),
        "cpu_advantage": max(0, eval_score),
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
        "strategy": CPU_STRATEGY,
        "insight": cpu_insight if 'cpu_insight' in locals() else None,
        "in_check": board.is_check(),
        "turn": "white" if board.turn == chess.WHITE else "black"
    })


@app.route("/legal-moves", methods=["POST"])
def legal_moves():
    data = request.get_json()
    if data is None or "square" not in data:
        return jsonify({"moves": []})

    try:
        from_sq = chess.parse_square(data["square"])
    except:
        return jsonify({"moves": []})

    # DAA UPDATED: Using custom Hybrid Constraint Backtracking + DP validator
    # This replaces board.legal_moves with our own project-specific implementation.
    custom_legal_moves = get_strictly_legal_moves(board)

    moves = [
        chess.square_name(m.to_square)
        for m in custom_legal_moves
        if m.from_square == from_sq
    ]

    return jsonify({"moves": moves})


@app.route("/board", methods=["GET"])
def get_board():
    """
    Return current board state for frontend sync.
    """
    return jsonify({
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "in_check": board.is_check(),
        "game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None
    })


# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
