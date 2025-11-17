import os
from flask import Flask, request, jsonify
from threading import Lock
from collections import deque
import copy
import time
import math
import random

# Import the official game logic for accurate simulation
from case_closed_game import Game, Direction, GameResult, AGENT, EMPTY

app = Flask(__name__)

# --- Global State & Configuration ---

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}
game_lock = Lock()

PARTICIPANT = "JENC"
AGENT_NAME = "Giannis"

# Game board dimensions
BOARD_WIDTH = 20
BOARD_HEIGHT = 18

# Time limit: 1800ms is safe for local-tester's 2s and judge's 4s
SEARCH_TIME_LIMIT_MS = 1800

# Branching factor estimate for time management
# (e.g., how much harder is depth N+1 than depth N)
BRANCHING_FACTOR_ESTIMATE = 6

# Helper maps
DIR_TO_STR = {
    Direction.UP: "UP", Direction.DOWN: "DOWN",
    Direction.LEFT: "LEFT", Direction.RIGHT: "RIGHT"
}
OPPOSITE_DIR = {
    Direction.UP: Direction.DOWN, Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT, Direction.RIGHT: Direction.LEFT
}

# --- Transposition Table (Memoization) ---
# This is the single biggest performance improvement
TRANSPOSITION_TABLE = {}
# TT_HIT_COUNT = 0 # Uncomment for debugging

# --- Helper Functions (Normalized from your code) ---

def normalize_pos(x, y):
    """Wraps coordinates for the torus board."""
    return (x % BOARD_WIDTH, y % BOARD_HEIGHT)

def manhattan_distance_torus(pos1, pos2):
    """Calculates Manhattan distance on a torus."""
    x1, y1 = pos1
    x2, y2 = pos2
    dx = min(abs(x2 - x1), BOARD_WIDTH - abs(x2 - x1))
    dy = min(abs(y2 - y1), BOARD_HEIGHT - abs(y2 - y1))
    return dx + dy

# --- Core AI Functions ---

def bfs_territory(board_grid, start_pos, opp_head, opp_region_set):
    """
    Optimized BFS (Flood Fill) to find reachable territory.
    It stops when it hits the opponent's known territory for a
    more accurate Voronoi-style count.
    """
    visited = {start_pos}
    queue = deque([start_pos])
    count = 0
    
    while queue:
        (x, y) = queue.popleft()
        count += 1
        
        for dx, dy in [(0, -1), (0, 1), (1, 0), (-1, 0)]:
            nx, ny = normalize_pos(x + dx, y + dy)
            next_pos = (nx, ny)
            
            if next_pos not in visited and board_grid[ny][nx] == EMPTY:
                # Don't invade opponent's immediate territory
                if next_pos in opp_region_set:
                    continue
                
                visited.add(next_pos)
                queue.append(next_pos)
    
    return count, visited

def get_simple_region(board_grid, start_pos, max_depth=10):
    """A quick BFS to get an idea of opponent territory."""
    visited = {start_pos}
    queue = deque([(start_pos, 0)])
    
    while queue:
        (x, y), depth = queue.popleft()
        if depth > max_depth:
            continue
        
        for dx, dy in [(0, -1), (0, 1), (1, 0), (-1, 0)]:
            nx, ny = normalize_pos(x + dx, y + dy)
            next_pos = (nx, ny)
            if next_pos not in visited and board_grid[ny][nx] == EMPTY:
                visited.add(next_pos)
                queue.append((next_pos, depth + 1))
    return visited

def evaluate_fast(game, player_number, depth_from_root):
    """
    A much faster, leaner heuristic.
    This lets us search 2-3 depths deeper, which is far more valuable
    than complex topological analysis.
    """
    my_agent = game.agent1 if player_number == 1 else game.agent2
    opp_agent = game.agent2 if player_number == 1 else game.agent1
    
    # --- 1. Terminal State Check ---
    # This is the most important part
    if not my_agent.alive and not opp_agent.alive:
        # Draw, tie-break on length
        return (my_agent.length - opp_agent.length) * 10
    if not my_agent.alive:
        # We died, this is terrible. Punish harder than being trapped.
        # Add depth_from_root to prefer losing later vs. sooner.
        return -10000000 + depth_from_root
    if not opp_agent.alive:
        # We won, this is great.
        # Subtract depth_from_root to prefer winning sooner.
        return 10000000 - depth_from_root
    
    my_head = my_agent.trail[-1]
    opp_head = opp_agent.trail[-1]
    board_grid = game.board.grid
    
    # --- 2. Territory Analysis (Fast Flood Fill) ---
    # Get a quick read on the opponent's near-region first
    opp_region = get_simple_region(board_grid, opp_head)
    
    # Now, calculate our territory, stopping if we hit theirs
    my_count, _ = bfs_territory(board_grid, my_head, opp_head, opp_region)
    
    # Do the same for them
    my_region = get_simple_region(board_grid, my_head)
    opp_count, _ = bfs_territory(board_grid, opp_head, my_head, my_region)
    
    # --- 3. Trap Check ---
    # This is the second most important part
    if my_count == 0:
        return -9000000 + depth_from_root  # We are trapped
    if opp_count == 0:
        return 9000000 - depth_from_root  # Opponent is trapped
    
    score = 0
    
    # --- 4. Heuristic Scoring ---
    
    # Territory is the main driver
    territory_score = (my_count - opp_count) * 500
    score += territory_score
    
    # Mobility (immediate options)
    my_mobility = sum(1 for dx, dy in [(0, -1), (0, 1), (1, 0), (-1, 0)]
                      if board_grid[normalize_pos(my_head[0] + dx, my_head[1] + dy)[1]]
                         [normalize_pos(my_head[0] + dx, my_head[1] + dy)[0]] == EMPTY)
    opp_mobility = sum(1 for dx, dy in [(0, -1), (0, 1), (1, 0), (-1, 0)]
                       if board_grid[normalize_pos(opp_head[0] + dx, opp_head[1] + dy)[1]]
                          [normalize_pos(opp_head[0] + dx, opp_head[1] + dy)[0]] == EMPTY)
    
    score += (my_mobility - opp_mobility) * 250
    
    # Boost advantage
    score += (my_agent.boosts_remaining - opp_agent.boosts_remaining) * 200
    
    # Trail length (tie-breaker for 200-turn limit)
    score += (my_agent.length - opp_agent.length) * 10
    
    # Aggression/Survival
    dist = manhattan_distance_torus(my_head, opp_head)
    if my_count > opp_count:
        # We have advantage - get closer to apply pressure
        score -= dist * 5
    else:
        # We're behind - keep distance to find more space
        score += dist * 5
    
    return score


def get_valid_moves(agent):
    """Get valid moves for agent (direction, boost)."""
    moves = []
    opposite = OPPOSITE_DIR.get(agent.direction)
    
    for direction in Direction:
        if direction == opposite:
            continue
        moves.append((direction, False))
        if agent.boosts_remaining > 0:
            moves.append((direction, True))
    
    # Fallback: if no moves, just go straight (will die, but must return a move)
    return moves if moves else [(agent.direction, False)]


def simulate_simultaneous_move(game, my_move, opp_move, player_number):
    """Simulate both agents moving."""
    sim_game = copy.deepcopy(game)
    my_dir, my_boost = my_move
    opp_dir, opp_boost = opp_move
    
    if player_number == 1:
        result = sim_game.step(my_dir, opp_dir, my_boost, opp_boost)
    else:
        result = sim_game.step(opp_dir, my_dir, opp_boost, my_boost)
    
    return sim_game, result


def order_moves_intelligently(game, moves, player_number):
    """
    Intelligent move ordering.
    Uses a quick, shallow heuristic to prioritize promising moves.
    """
    my_agent = game.agent1 if player_number == 1 else game.agent2
    opp_agent = game.agent2 if player_number == 1 else game.agent1
    opp_head = opp_agent.trail[-1]
    scored_moves = []
    
    for move in moves:
        direction, use_boost = move
        score = 0
        
        # Prefer continuing straight
        if direction == my_agent.direction:
            score += 100
        
        # Check next position
        dx, dy = direction.value
        my_head = my_agent.trail[-1]
        next_pos = normalize_pos(my_head[0] + dx, my_head[1] + dy)
        
        if game.board.grid[next_pos[1]][next_pos[0]] == EMPTY:
            score += 5000
            
            # Quick territory estimate (shallow BFS)
            quick_region = get_simple_region(game.board.grid, next_pos, max_depth=5)
            score += len(quick_region) * 10
            
            # Prefer moving away from opponent if we're weak
            dist_to_opp = manhattan_distance_torus(next_pos, opp_head)
            score += dist_to_opp * 5
        else:
            score -= 100000  # Strong penalty for suicide
        
        # Slight penalty for using boost to conserve it
        if use_boost:
            score -= 50
        
        scored_moves.append((score, move))
    
    scored_moves.sort(reverse=True, key=lambda x: x[0])
    return [move for _, move in scored_moves]


def get_state_hash(game):
    """
    Creates a fast, hashable key for the current game state.
    Used by the Transposition Table.
    """
    # Hashing the full grid is too slow.
    # Hashing trails, lengths, and boosts captures the full unique state.
    return (
        frozenset(game.agent1.trail),
        frozenset(game.agent2.trail),
        game.agent1.boosts_remaining,
        game.agent2.boosts_remaining
    )

def negamax_with_pruning(game, player_number, depth, alpha, beta, start_time, depth_from_root):
    """
    This is the core search algorithm.
    It's a "Maximin" search for simultaneous moves, enhanced with
    alpha-beta pruning and a transposition table.
    """
    global TRANSPOSITION_TABLE
    # global TT_HIT_COUNT # Uncomment for debugging

    # --- 1. Time Check ---
    if (time.time() - start_time) * 1000 > SEARCH_TIME_LIMIT_MS:
        return None, 0  # Signal a timeout

    # --- 2. Transposition Table Check ---
    state_key = (get_state_hash(game), depth, player_number)
    cached = TRANSPOSITION_TABLE.get(state_key)
    if cached:
        # TT_HIT_COUNT += 1 # Uncomment for debugging
        return cached

    # --- 3. Base Case: Terminal State or Depth Limit ---
    my_agent = game.agent1 if player_number == 1 else game.agent2
    opp_agent = game.agent2 if player_number == 1 else game.agent1

    if not my_agent.alive or not opp_agent.alive or depth == 0:
        score = evaluate_fast(game, player_number, depth_from_root)
        return None, score
    
    # --- 4. Recursive Search (Maximin) ---
    my_moves = get_valid_moves(my_agent)
    if not my_moves:
        # We are trapped, but 'alive'
        return None, -9000000 + depth_from_root

    # Order our moves for better alpha-beta pruning
    my_moves = order_moves_intelligently(game, my_moves, player_number)
    
    best_move = my_moves[0]  # Default to the "best guess"
    best_score = -float('inf')
    
    # --- Our Move Loop (MAX player) ---
    for my_move in my_moves:
        
        # Find the opponent's "best" response (worst for us)
        opp_moves = get_valid_moves(opp_agent)
        if not opp_moves:
            # Opponent is trapped, simulate with a "dummy" move
            opp_moves = [(opp_agent.direction, False)]
        
        # Order opponent moves to find the worst-case faster
        opp_moves = order_moves_intelligently(game, opp_moves, 2 if player_number == 1 else 1)

        worst_score_for_this_move = float('inf')
        
        # --- Opponent Move Loop (MIN player) ---
        # This is the "min" part of maximin
        for opp_move in opp_moves:
            
            sim_game, result = simulate_simultaneous_move(game, my_move, opp_move, player_number)
            
            score = 0
            if result is not None:
                # Game ended
                score = evaluate_fast(sim_game, player_number, depth_from_root)
            else:
                # Recurse
                _, score = negamax_with_pruning(sim_game, player_number, depth - 1,
                                               -beta, -alpha, start_time, depth_from_root + 1)
                if score is None:
                    return None, 0  # Propagate timeout
                
                # This isn't a true negamax flip, just part of alpha-beta
                # The "min" loop handles the opponent's perspective
            
            worst_score_for_this_move = min(worst_score_for_this_move, score)
            
            # Opponent's alpha-beta prune (standard alpha-beta)
            # (Note: This is subtly different from a pure negamax's beta)
            if worst_score_for_this_move <= alpha:
                break
        
        # --- End Opponent Loop ---
        
        # We (MAX) pick the move that has the best "worst-case"
        if worst_score_for_this_move > best_score:
            best_score = worst_score_for_this_move
            best_move = my_move
        
        # Our alpha-beta prune
        alpha = max(alpha, best_score)
        if beta <= alpha:
            break  # Beta cutoff
        
        # Check time in the outer loop as well
        if (time.time() - start_time) * 1000 > SEARCH_TIME_LIMIT_MS:
            break
    
    # --- 5. Store in Transposition Table ---
    TRANSPOSITION_TABLE[state_key] = (best_move, best_score)
    return best_move, best_score


def iterative_deepening_search(game, player_number):
    """
    Runs the search with progressively deeper limits
    until the time limit is approached.
    """
    start_time = time.time()
    best_move = None
    best_score = -float('inf')
    
    # Get a "safe" default move (continue straight)
    my_agent = game.agent1 if player_number == 1 else game.agent2
    best_move = (my_agent.direction, False) # Default
    
    last_depth_time = 0.0
    
    # Max depth is high; time limit will stop it
    for depth in range(1, 30):
        depth_start_time = time.time()
        
        # Clear the T-table for each *new* root search
        # This is often better as hashes from different depths conflict
        # A more advanced TT would store depth, but this is safer
        global TRANSPOSITION_TABLE
        TRANSPOSITION_TABLE.clear()
        # global TT_HIT_COUNT
        # TT_HIT_COUNT = 0
        
        move, score = negamax_with_pruning(game, player_number, depth,
                                           -float('inf'), float('inf'),
                                           start_time, 0)
        
        elapsed_since_start = (time.time() - start_time) * 1000
        
        if move is None or elapsed_since_start > SEARCH_TIME_LIMIT_MS:
            # Timeout occurred during search, discard result
            # and break (we'll use the result from the *previous* depth)
            break
        
        # Valid search completed, store the results
        best_move = move
        best_score = score
        last_depth_time = (time.time() - depth_start_time) * 1000
        
        # print(f"Depth {depth} complete: {move} (score: {score}) [time: {last_depth_time:.0f}ms] [TT Hits: {TT_HIT_COUNT}]") # Debug
        
        # --- Smart Time Management ---
        # Estimate time for next depth
        remaining_time = SEARCH_TIME_LIMIT_MS - elapsed_since_start
        estimated_next_time = last_depth_time * BRANCHING_FACTOR_ESTIMATE
        
        if estimated_next_time > remaining_time * 0.8:
            # If next depth will *probably* time out, stop now
            # and use the current best move.
            break
            
        # Early exit if we found a forced win/loss
        if abs(score) > 9000000:
            break
            
    return best_move, best_score


# --- Flask API Endpoints ---

def _update_local_game_from_post(data: dict):
    """Update local game state from judge's POST."""
    with game_lock:
        LAST_POSTED_STATE.clear()
        LAST_POSTED_STATE.update(data)
        
        try:
            if "board" in data:
                GLOBAL_GAME.board.grid = data["board"]
            # Sync agents
            for agent_num in [1, 2]:
                agent = GLOBAL_GAME.agent1 if agent_num == 1 else GLOBAL_GAME.agent2
                prefix = f"agent{agent_num}"
                
                if f"{prefix}_trail" in data:
                    agent.trail = deque(tuple(p) for p in data[f"{prefix}_trail"])
                if f"{prefix}_length" in data:
                    agent.length = int(data[f"{prefix}_length"])
                if f"{prefix}_alive" in data:
                    agent.alive = bool(data[f"{prefix}_alive"])
                if f"{prefix}_boosts" in data:
                    agent.boosts_remaining = int(data[f"{prefix}_boosts"])
                
                # Infer direction (critical)
                if len(agent.trail) >= 2:
                    head = agent.trail[-1]
                    prev = agent.trail[-2]
                    dx, dy = head[0] - prev[0], head[1] - prev[1]
                    
                    # Handle torus wrap
                    if abs(dx) > BOARD_WIDTH // 2: dx = -1 if dx > 0 else 1
                    if abs(dy) > BOARD_HEIGHT // 2: dy = -1 if dy > 0 else 1
                    
                    for d in Direction:
                        if d.value == (dx, dy):
                            agent.direction = d
                            break
                            
            if "turn_count" in data:
                GLOBAL_GAME.turns = int(data["turn_count"])
        except Exception as e:
            print(f"Error updating state: {e}")
            GLOBAL_GAME.reset() # Reset on error to avoid corruption

@app.route("/", methods=["GET"])
def info():
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME}), 200

@app.route("/send-state", methods=["POST"])
def receive_state():
    data = request.get_json()
    if not data:
        return jsonify({"error": "no json body"}), 400
    _update_local_game_from_post(data)
    return jsonify({"status": "state received"}), 200

@app.route("/send-move", methods=["GET"])
def send_move():
    player_number = request.args.get("player_number", default=1, type=int)
    
    with game_lock:
        game_copy = copy.deepcopy(GLOBAL_GAME)
        turn_count = game_copy.turns
    
    try:
        best_move_tuple, score = iterative_deepening_search(game_copy, player_number)
        
        if best_move_tuple is None:
            # Fallback in case of error
            my_agent = game_copy.agent1 if player_number == 1 else game_copy.agent2
            best_move_tuple = (my_agent.direction, False)
        
        move_dir, use_boost = best_move_tuple
        move_str = DIR_TO_STR[move_dir]
        
        if use_boost:
            move_str += ":BOOST"
        
        print(f"Turn {turn_count} (P{player_number}): Chose {move_str} (eval: {score:.0f})")
        
    except Exception as e:
        print(f"!!! CRITICAL ERROR IN SEARCH: {e}")
        move_str = "RIGHT" # Failsafe
    
    return jsonify({"move": move_str}), 200

@app.route("/end", methods=["POST"])
def end_game():
    data = request.get_json()
    if data:
        _update_local_game_from_post(data)
        print(f"--- Game Over: {data.get('result', 'UNKNOWN')} ---")
    
    with game_lock:
        GLOBAL_GAME.reset()
    
    # Clear table at end of match
    global TRANSPOSITION_TABLE
    TRANSPOSITION_TABLE.clear()
    
    return jsonify({"status": "acknowledged"}), 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5008"))
    print(f"Starting agent '{AGENT_NAME}' on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)