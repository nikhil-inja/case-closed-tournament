import os
import uuid
from flask import Flask, request, jsonify
from threading import Lock
from collections import deque
import random
import math

from case_closed_game import Game, Direction, GameResult

# Flask API server setup
app = Flask(__name__)

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}

game_lock = Lock()
 
PARTICIPANT = "Apache"
AGENT_NAME = "ClaoudyDave"


@app.route("/", methods=["GET"])
def info():
    """Basic health/info endpoint used by the judge to check connectivity.

    Returns participant and agent_name (so Judge.check_latency can create Agent objects).
    """
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME}), 200


def _update_local_game_from_post(data: dict):
    """Update the local GLOBAL_GAME using the JSON posted by the judge.

    The judge posts a dictionary with keys matching the Judge.send_state payload
    (board, agent1_trail, agent2_trail, agent1_length, agent2_length, agent1_alive,
    agent2_alive, agent1_boosts, agent2_boosts, turn_count).
    """
    with game_lock:
        LAST_POSTED_STATE.clear()
        LAST_POSTED_STATE.update(data)

        if "board" in data:
            try:
                GLOBAL_GAME.board.grid = data["board"]
            except Exception:
                pass

        if "agent1_trail" in data:
            GLOBAL_GAME.agent1.trail = deque(tuple(p) for p in data["agent1_trail"]) 
        if "agent2_trail" in data:
            GLOBAL_GAME.agent2.trail = deque(tuple(p) for p in data["agent2_trail"]) 
        if "agent1_length" in data:
            GLOBAL_GAME.agent1.length = int(data["agent1_length"])
        if "agent2_length" in data:
            GLOBAL_GAME.agent2.length = int(data["agent2_length"])
        if "agent1_alive" in data:
            GLOBAL_GAME.agent1.alive = bool(data["agent1_alive"])
        if "agent2_alive" in data:
            GLOBAL_GAME.agent2.alive = bool(data["agent2_alive"])
        if "agent1_boosts" in data:
            GLOBAL_GAME.agent1.boosts_remaining = int(data["agent1_boosts"])
        if "agent2_boosts" in data:
            GLOBAL_GAME.agent2.boosts_remaining = int(data["agent2_boosts"])
        if "turn_count" in data:
            GLOBAL_GAME.turns = int(data["turn_count"])


@app.route("/send-state", methods=["POST"])
def receive_state():
    """Judge calls this to push the current game state to the agent server.

    The agent should update its local representation and return 200.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "no json body"}), 400
    _update_local_game_from_post(data)
    return jsonify({"status": "state received"}), 200


@app.route("/send-move", methods=["GET"])
def send_move():
    """Judge calls this (GET) to request the agent's move for the current tick.

    Query params the judge sends (optional): player_number, attempt_number,
    random_moves_left, turn_count. Agents can use this to decide.
    
    Return format: {"move": "DIRECTION"} or {"move": "DIRECTION:BOOST"}
    where DIRECTION is UP, DOWN, LEFT, or RIGHT
    and :BOOST is optional to use a speed boost (move twice)
    """
    player_number = request.args.get("player_number", default=1, type=int)

    with game_lock:
        state = dict(LAST_POSTED_STATE)   
        my_agent = GLOBAL_GAME.agent1 if player_number == 1 else GLOBAL_GAME.agent2
        boosts_remaining = my_agent.boosts_remaining
        other_agent = GLOBAL_GAME.agent1 if player_number == 2 else GLOBAL_GAME.agent2
    # -----------------your code here-------------------
    # Simple example: always go RIGHT (replace this with your logic)
    # To use a boost: move = "RIGHT:BOOST"
        # -----------------your code here-------------------
    map_grid = GLOBAL_GAME.board.grid
    height = len(map_grid)
    width = len(map_grid[0]) if height > 0 else 0

    if width == 0:
        return jsonify({"move": "UP"}), 200

    my_trail = list(my_agent.trail)
    other_trail = list(other_agent.trail)

    if not my_trail or not other_trail:
        return jsonify({"move": "UP"}), 200

    my_pos = my_trail[-1]
    enemy_pos = other_trail[-1]
    x, y = my_pos
    ex, ey = enemy_pos

    directions = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0)
    }

    def flood_fill_advanced(start_x, start_y, grid, w, h, max_depth=50):
        """Advanced flood fill that returns space count and analyzes territory quality."""
        visited = set()
        queue = deque([(start_x, start_y, 0)])
        visited.add((start_x, start_y))
        space_count = 0
        avg_depth = 0
        
        while queue and len(visited) < max_depth * 2:
            cx, cy, depth = queue.popleft()
            space_count += 1
            avg_depth += depth
            
            if depth >= max_depth:
                continue
                
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx = (cx + dx + w) % w
                ny = (cy + dy + h) % h
                
                if (nx, ny) not in visited and grid[ny][nx] == 0:
                    visited.add((nx, ny))
                    queue.append((nx, ny, depth + 1))
        
        avg_depth = avg_depth / space_count if space_count > 0 else 0
        return space_count, avg_depth, visited

    def voronoi_territory(my_x, my_y, enemy_x, enemy_y, grid, w, h):
        """Calculate which empty spaces are closer to us vs enemy (territory control)."""
        my_territory = 0
        enemy_territory = 0
        
        for cy in range(h):
            for cx in range(w):
                if grid[cy][cx] != 0:
                    continue
                
                # Calculate wrapped distance to both players
                my_dist_x = min(abs(cx - my_x), w - abs(cx - my_x))
                my_dist_y = min(abs(cy - my_y), h - abs(cy - my_y))
                my_dist = my_dist_x + my_dist_y
                
                enemy_dist_x = min(abs(cx - enemy_x), w - abs(cx - enemy_x))
                enemy_dist_y = min(abs(cy - enemy_y), h - abs(cy - enemy_y))
                enemy_dist = enemy_dist_x + enemy_dist_y
                
                if my_dist < enemy_dist:
                    my_territory += 1
                elif enemy_dist < my_dist:
                    enemy_territory += 1
        
        return my_territory, enemy_territory

    def is_chokepoint(px, py, grid, w, h):
        """Detect if a position is a chokepoint (narrow passage)."""
        exits = 0
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx = (px + dx + w) % w
            ny = (py + dy + h) % h
            if grid[ny][nx] == 0:
                exits += 1
        return exits <= 2

    # Calculate territorial control
    my_territory, enemy_territory = voronoi_territory(x, y, ex, ey, map_grid, width, height)
    turn_count = state.get("turn_count", 0)
    
    # Determine game phase and strategy
    total_territory = my_territory + enemy_territory
    territory_ratio = my_territory / max(enemy_territory, 1)
    
    is_winning = territory_ratio > 1.2
    is_losing = territory_ratio < 0.8
    is_early_game = turn_count < 20
    is_mid_game = 20 <= turn_count < 60
    is_late_game = turn_count >= 60

    # Score each possible move
    move_scores = {}
    move_analysis = {}
    
    for dir_name, (dx, dy) in directions.items():
        nx = (x + dx + width) % width
        ny = (y + dy + height) % height
        
        if map_grid[ny][nx] != 0:
            move_scores[dir_name] = -1_000_000
            continue
        
        score = 0
        
        # 1. SURVIVAL: Flood fill from this position
        space_count, avg_depth, reachable = flood_fill_advanced(nx, ny, map_grid, width, height)
        score += space_count * 15.0
        score += avg_depth * 2.0  # Prefer moves that lead to deeper spaces
        
        # 2. TERRITORY CONTROL: How does this move affect our territory?
        move_my_terr, move_enemy_terr = voronoi_territory(nx, ny, ex, ey, map_grid, width, height)
        territory_change = move_my_terr - my_territory
        score += territory_change * 3.0
        
        # 3. ENEMY DISTANCE: Dynamic based on strategy
        dist_x = min(abs(nx - ex), width - abs(nx - ex))
        dist_y = min(abs(ny - ey), height - abs(ny - ey))
        enemy_dist = dist_x + dist_y
        
        if is_losing and not is_early_game:
            # Aggressive: try to cut off enemy or force them into bad positions
            if enemy_dist < 5:
                score += (5 - enemy_dist) * 20  # Move towards enemy
            score -= enemy_dist * 2
        elif is_winning:
            # Defensive: maintain space advantage, avoid risky confrontations
            if enemy_dist < 3:
                score -= 100  # Avoid close contact
            else:
                score += enemy_dist * 1.5
        else:
            # Balanced: slight preference for distance
            if enemy_dist < 2:
                score -= 200
            else:
                score += enemy_dist * 0.5
        
        # 4. CHOKEPOINT AWARENESS
        if is_chokepoint(nx, ny, map_grid, width, height):
            score -= 30  # Avoid narrow passages unless necessary
        
        # 5. WALL AVOIDANCE: Stay away from edges if possible
        center_x, center_y = width // 2, height // 2
        dist_to_center = min(abs(nx - center_x), width - abs(nx - center_x)) + \
                        min(abs(ny - center_y), height - abs(ny - center_y))
        score -= dist_to_center * 0.3
        
        # 6. CUTTING OFF ENEMY: Check if we can trap them
        if (ex, ey) in reachable:
            # Enemy is in our reachable zone - check their escape routes
            enemy_space, _, _ = flood_fill_advanced(ex, ey, map_grid, width, height, max_depth=20)
            if enemy_space < space_count * 0.7:
                score += 50  # This move gives us more space than enemy!
        
        # 7. RANDOMIZATION: Break ties and avoid patterns
        score += random.uniform(-0.5, 0.5)
        
        move_scores[dir_name] = score
        move_analysis[dir_name] = {
            "space": space_count,
            "territory": move_my_terr,
            "enemy_dist": enemy_dist
        }

    # Choose best move
    if not move_scores:
        move = "UP"
    else:
        move = max(move_scores, key=move_scores.get)
    
    # BOOST LOGIC: Strategic boost usage
    best_score = move_scores.get(move, -1_000_000)
    should_boost = False
    
    if boosts_remaining > 0:
        # Check if double move is safe
        (dx, dy) = directions[move]
        nx1 = (x + dx + width) % width
        ny1 = (y + dy + height) % height
        nx2 = (nx1 + dx + width) % width
        ny2 = (ny1 + dy + height) % height
        
        boost_safe = map_grid[ny1][nx1] == 0 and map_grid[ny2][nx2] == 0
        
        if boost_safe:
            # Boost in critical situations
            space_analysis = move_analysis.get(move, {}).get("space", 0)
            
            # 1. Emergency escape (trapped with little space)
            if space_analysis < 20:
                should_boost = True
            
            # 2. Aggressive move when losing (close to enemy)
            elif is_losing and move_analysis.get(move, {}).get("enemy_dist", 100) < 4:
                should_boost = True
            
            # 3. Territory grab when winning (expand control)
            elif is_winning and turn_count % 10 == 0:
                should_boost = True
            
            # 4. Late game pressure
            elif is_late_game and random.random() < 0.3:
                should_boost = True
    
    if should_boost:
        move = f"{move}:BOOST"
                



    
    # Example: Use boost if available and it's late in the game
    # turn_count = state.get("turn_count", 0)
    # if boosts_remaining > 0 and turn_count > 50:
    #     move = "RIGHT:BOOST"
    # -----------------end code here--------------------

    return jsonify({"move": move}), 200


@app.route("/end", methods=["POST"])
def end_game():
    """Judge notifies agent that the match finished and provides final state.

    We update local state for record-keeping and return OK.
    """
    data = request.get_json()
    if data:
        _update_local_game_from_post(data)
    return jsonify({"status": "acknowledged"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="0.0.0.0", port=port, debug=True)