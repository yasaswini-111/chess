import chess
import random
from backend.evaluation import evaluate_material

# ==============================
# ADVANCED DP: ZOBRIST HASHING
# ==============================

class ZobristHasher:
    """
    Zobrist Hashing: A technique to transform a board state into a 64-bit integer.
    This is the core of high-performance Dynamic Programming in Chess.
    Instead of slow string hashing (FEN), we use bitwise XOR operations.
    """
    def __init__(self):
        # Piece indices for the table: (Color, Type)
        self.piece_to_idx = {
            (chess.WHITE, chess.PAWN): 0, (chess.WHITE, chess.KNIGHT): 1,
            (chess.WHITE, chess.BISHOP): 2, (chess.WHITE, chess.ROOK): 3,
            (chess.WHITE, chess.QUEEN): 4, (chess.WHITE, chess.KING): 5,
            (chess.BLACK, chess.PAWN): 6, (chess.BLACK, chess.KNIGHT): 7,
            (chess.BLACK, chess.BISHOP): 8, (chess.BLACK, chess.ROOK): 9,
            (chess.BLACK, chess.QUEEN): 10, (chess.BLACK, chess.KING): 11,
        }
        
        # 12 pieces x 64 squares random numbers
        self.table = [[random.getrandbits(64) for _ in range(64)] for _ in range(12)]
        
        # Random number for turn
        self.turn_hash = random.getrandbits(64)

    def get_hash(self, board: chess.Board):
        """Computes the 64-bit Zobrist hash of the current board state."""
        h = 0
        
        # 1. XOR the pieces
        for square, piece in board.piece_map().items():
            idx = self.piece_to_idx[(piece.color, piece.piece_type)]
            h ^= self.table[idx][square]
            
        # 2. XOR the turn
        if board.turn == chess.BLACK:
            h ^= self.turn_hash
            
        return h

# Initialize the global hasher
hasher = ZobristHasher()

def get_material_balance(board: chess.Board):
    """Simple material counting for capture search"""
    return evaluate_material(board)

# ==============================
# DYNAMIC PROGRAMMING: MEMOIZATION TABLES
# ==============================
# We now use the Zobrist Hash (int) as the key for maximum speed.
mate_memo = {}
path_memo = {}
capture_memo = {}
check_memo = {}

# 1️⃣ Mate-in-N Solver (Decision Backtracking + DP)
def is_mate_in_n(board: chess.Board, depth: int, maximizing: bool):
    """
    Returns True if the current side can force a checkmate within 'depth' plies.
    DP: Uses 'mate_memo' with Zobrist Key to avoid re-calculating same board states.
    """
    # DP: Check if we've solved this exact subproblem before
    board_hash = hasher.get_hash(board)
    state_key = (board_hash, depth, maximizing)
    
    if state_key in mate_memo:
        return mate_memo[state_key]

    # Base Case: We've reached the depth or the game is over
    if board.is_checkmate():
        return True
    if depth == 0:
        return board.is_checkmate()
    
    moves = list(board.legal_moves)
    if not moves: # Stalemate or Game Over without Mate
        return False

    result = False
    if maximizing:
        # If it's our turn, we only need ONE move to lead to a forced win.
        for move in moves:
            board.push(move)
            found = is_mate_in_n(board, depth - 1, False)
            board.pop() # Backtrack (Undo)
            if found:
                result = True
                break
    else:
        # If it's the opponent's turn, ALL their moves must still lead to mate.
        result = True
        for move in moves:
            board.push(move)
            found = is_mate_in_n(board, depth - 1, True)
            board.pop() # Backtrack (Undo)
            if not found: # Opponent found a way to escape
                result = False
                break
    
    # DP: Memoize the result
    mate_memo[state_key] = result
    return result

# 2️⃣ Puzzle Solver (Enumerating All Solutions + DP)
def find_all_mate_paths(board: chess.Board, depth: int):
    """
    Finds ALL sequences of moves that lead to a checkmate at exactly 'depth' plies.
    DP: Memoizes discovered paths using Zobrist Hash + Depth.
    """
    board_hash = hasher.get_hash(board)
    state_key = (board_hash, depth)
    
    if state_key in path_memo:
        return [list(p) for p in path_memo[state_key]]

    # Base Case
    if depth == 0:
        if board.is_checkmate():
            return [[]]
        return []

    results = []
    for move in board.legal_moves:
        board.push(move)
        sub_paths = find_all_mate_paths(board, depth - 1)
        for p in sub_paths:
            results.append([move.uci()] + p)
        board.pop() # Backtrack
        
    path_memo[state_key] = results
    return results

# 3️⃣ Capture Sequence Finder (Constrained Backtracking + DP)
def find_winning_captures(board: chess.Board, depth: int, initial_material: float):
    """
    Finds sequences of ONLY capture moves that result in a material gain.
    DP: Uses Zobrist hash + current material balance to prune the search.
    """
    current_bal = get_material_balance(board)
    board_hash = hasher.get_hash(board)
    state_key = (board_hash, depth, current_bal)
    
    if state_key in capture_memo:
        return capture_memo[state_key]

    results = []
    if current_bal > initial_material:
        results.append({"path": [], "gain": current_bal - initial_material})

    if depth > 0:
        capture_moves = [m for m in board.legal_moves if board.is_capture(m)]
        for move in capture_moves:
            board.push(move)
            sub_results = find_winning_captures(board, depth - 1, initial_material)
            for res in sub_results:
                results.append({
                    "path": [move.uci()] + res["path"],
                    "gain": res["gain"]
                })
            board.pop() # Backtrack
        
    capture_memo[state_key] = results
    return results

# 4️⃣ Legal Move Validator (Constraint Backtracking + DP)
def get_strictly_legal_moves(board: chess.Board):
    """
    Filters pseudo-legal moves by checking if they leave the king in check.
    DP: Uses Zobrist hashing for O(1) state lookup (check_memo).
    This manually implements what board.legal_moves does under the hood.
    """
    legal_moves = []
    pseudo_legal = board.generate_pseudo_legal_moves()
    
    for move in pseudo_legal:
        board.push(move)
        
        # DP: We only need the board state (no depth) for a check-validation.
        board_hash = hasher.get_hash(board)
        
        if board_hash in check_memo:
            is_check = check_memo[board_hash]
        else:
            # We check if the player who JUST MOVED left their king in check.
            # After board.push, it's the other player's turn.
            # So we check if the new current player attacks the king of the player who just moved.
            is_check = board.is_attacked_by(board.turn, board.king(not board.turn))
            check_memo[board_hash] = is_check
            
        if not is_check:
            legal_moves.append(move)
        
        board.pop() # Backtrack (Undo)
        
    return legal_moves

# ==============================
# 5️⃣ THE ULTIMATE HYBRID: BACKTRACKING + DP SEARCH
# ==============================

# Global Transposition Table (Dynamic Programming Cache)
# Key: (Zobrist Hash, Depth, Maximizing) -> Value: Eval Score
hybrid_search_memo = {}

def hybrid_dp_backtracking_search(board: chess.Board, depth: int, alpha: float, beta: float, maximizing: bool):
    """
    A unified algorithm that demonstrates:
    1. BACKTRACKING: Comprehensive state-space exploration (Minimax).
    2. DP: Zobrist Hashing + Transposition Table to skip duplicate states.
    3. CONSTRAINT SATISFACTION: Using get_strictly_legal_moves for early pruning.
    4. OPTIMIZATION: Alpha-Beta Pruning to skip unproductive branches.
    """
    board_hash = hasher.get_hash(board)
    state_key = (board_hash, depth, maximizing)

    # DP: Memoization check
    if state_key in hybrid_search_memo:
        return hybrid_search_memo[state_key]

    # Base Cases: Game over or depth limit reached
    if board.is_checkmate():
        return 1000 if not maximizing else -1000 # If BLACK wins, positive score
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return evaluate_material(board)

    # Constraint Backtracking: Use our custom legal move generator instead of chess.Board.legal_moves
    moves = get_strictly_legal_moves(board)

    if maximizing:
        max_eval = float('-inf')
        for move in moves:
            board.push(move) # Backtracking Step
            eval = hybrid_dp_backtracking_search(board, depth - 1, alpha, beta, False)
            board.pop()      # Backtracking Undo
            
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break # Alpha-Beta Pruning
        
        # DP: Store in Transposition Table
        hybrid_search_memo[state_key] = max_eval
        return max_eval
    else:
        min_eval = float('inf')
        for move in moves:
            board.push(move) # Backtracking Step
            eval = hybrid_dp_backtracking_search(board, depth - 1, alpha, beta, True)
            board.pop()      # Backtracking Undo
            
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break # Alpha-Beta Pruning
        
        # DP: Store in Transposition Table
        hybrid_search_memo[state_key] = min_eval
        return min_eval

def daa_orchestrator(board: chess.Board, depth: int, base_strategy_func):
    """
    Expert DAA Orchestrator:
    Automatically applies specialized Backtracking and DP tools at every step.
    Only falls back to the base strategy if no immediate tactical win is found.
    """
    # 1. MATE SOLVER (Backtracking + DP)
    # Check if a forced win exists within a reasonable depth
    mate_depth = 3
    if is_mate_in_n(board.copy(), mate_depth, True):
        paths = find_all_mate_paths(board.copy(), mate_depth)
        if paths:
            return chess.Move.from_uci(paths[0][0]), f"🎯 MATE FOUND: Backtracking discovered a forced win in {len(paths[0])} steps!"

    # 2. CAPTURE DP (Zobrist DP + Backtracking)
    # Identifynet material gain opportunities
    initial_mat = evaluate_material(board)
    capture_sequences = find_winning_captures(board.copy(), 3, initial_mat)
    if capture_sequences:
        best_seq = sorted(capture_sequences, key=lambda x: x['gain'], reverse=True)[0]
        if best_seq['gain'] >= 1: 
            return chess.Move.from_uci(best_seq['path'][0]), f"⚔️ TACTICAL STRIKE: DP analyzed a sequence netting +{best_seq['gain']} material."

    # 3. CENTER OPTIMIZER (Positional DP)
    # Focus on development in the early game
    if board.fullmove_number < 12:
        score, path = find_best_center_sequence(board.copy(), 2, board.turn)
        if path:
            return chess.Move.from_uci(path[0]), "🏰 POSITIONAL: Center Control Optimizer selected this move for board dominance."

    # 4. BASE STRATEGY FALLBACK
    # Run the selected core algorithm (Minimax, Alphabeta take depth, Greedy does not)
    if base_strategy_func.__name__ == "greedy_cpu_move":
        move = base_strategy_func(board)
    else:
        move = base_strategy_func(board, depth=depth)
        
    strategy_name = base_strategy_func.__name__.replace("_cpu_move", "").capitalize()
    return move, f"🧠 {strategy_name}: Move determined via core search algorithm."

# ==============================
# 6️⃣ CENTER CONTROL OPTIMIZER (BACKTRACKING + DP)
# ==============================
center_memo = {}
CENTERS = [chess.D4, chess.D5, chess.E4, chess.E5]

def evaluate_center_control(board: chess.Board, color: bool):
    """
    Heuristic: Count how many center squares are controlled/occupied by the given color.
    DAA logic: Reward for both occupying and attacking the 'golden' squares.
    """
    score = 0
    for sq in CENTERS:
        # Reward for attacking the center
        if board.is_attacked_by(color, sq):
            score += 1
        # Doubled reward for actually occupying the center
        p = board.piece_at(sq)
        if p and p.color == color:
            score += 2
    return score

def find_best_center_sequence(board: chess.Board, depth: int, color: bool):
    """
    Searches for a sequence of moves that maximizes the 'Center Control' score.
    BACKTRACKING: Explores all move combinations up to depth.
    DP: Uses Zobrist hashing to avoid re-evaluating the same positional control.
    """
    board_hash = hasher.get_hash(board)
    state_key = (board_hash, depth, color)
    
    if state_key in center_memo:
        return center_memo[state_key]

    # Base Case
    if depth == 0:
        return evaluate_center_control(board, color), []

    max_score = -1
    best_path = []
    
    # We explore all legal moves (Backtracking)
    for move in board.legal_moves:
        board.push(move)
        # We recursively call to find the best resulting state
        score, path = find_best_center_sequence(board, depth - 1, color)
        board.pop()
        
        if score > max_score:
            max_score = score
            best_path = [move.uci()] + path
            
    # DP: Memoize the result to avoid redundant calculations
    center_memo[state_key] = (max_score, best_path)
    return max_score, best_path
