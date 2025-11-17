"""
Case Closed - Advanced RL-Powered Agent
Combines heuristic strategy with trained neural networks for maximum performance
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify
from threading import Lock
from collections import deque
from case_closed_game import Game, Direction, GameResult

app = Flask(__name__)

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}
game_lock = Lock()

PARTICIPANT = "WinningTeam"
AGENT_NAME = "ChampionAgent"

# ===========================
# NEURAL NETWORK ARCHITECTURE
# ===========================

class TronQNetwork(nn.Module):
    """Deep Q-Network for learning optimal moves"""
    
    def __init__(self, input_size=367, hidden_sizes=[256, 256, 128], output_size=4):
        super(TronQNetwork, self).__init__()
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class TronPolicyNetwork(nn.Module):
    """Policy network for actor-critic learning"""
    
    def __init__(self, input_size=367, hidden_sizes=[256, 128], output_size=4):
        super(TronPolicyNetwork, self).__init__()
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_size = hidden_size
        
        self.network = nn.Sequential(*layers)
        self.policy_head = nn.Linear(prev_size, output_size)
        self.value_head = nn.Linear(prev_size, 1)
    
    def forward(self, x):
        features = self.network(x)
        policy = torch.softmax(self.policy_head(features), dim=-1)
        value = self.value_head(features)
        return policy, value


# ===========================
# HYBRID EVALUATOR (RL + Heuristic)
# ===========================

class HybridMoveEvaluator:
    """Combines RL neural networks with heuristic fallback"""
    
    def __init__(self):
        self.device = torch.device('cpu')  # CPU for deployment
        self.q_network = None
        self.policy_network = None
        self.models_loaded = False
        self.action_map = {0: Direction.UP, 1: Direction.DOWN, 2: Direction.LEFT, 3: Direction.RIGHT}
        self.action_names = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
        
        # Try to load pre-trained models
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained neural networks if available"""
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            q_path = os.path.join(here, "../player_utils/likithkancharlapalli/tournament_q.pt")
            policy_path = os.path.join(here, "../player_utils/likithkancharlapalli/tournament_policy.pt")
            
            if os.path.exists(q_path) and os.path.exists(policy_path):
                self.q_network = TronQNetwork().to(self.device).eval()
                self.policy_network = TronPolicyNetwork().to(self.device).eval()
                
                self.q_network.load_state_dict(torch.load(q_path, map_location=self.device))
                self.policy_network.load_state_dict(torch.load(policy_path, map_location=self.device))
                
                self.models_loaded = True
        except Exception as e:
            # Models not available, will use pure heuristic
            pass
    
    def state_to_tensor(self, board, my_pos, opp_pos, my_length, opp_length, turn_count):
        """Convert game state to neural network input"""
        features = []
        
        # Flatten board
        flat_board = np.array(board).flatten() / 1.0
        features.extend(flat_board)
        
        # Normalize positions
        features.extend([my_pos[0] / 20.0, my_pos[1] / 18.0])
        features.extend([opp_pos[0] / 20.0, opp_pos[1] / 18.0])
        
        # Normalize trail lengths
        features.append(my_length / 360.0)
        features.append(opp_length / 360.0)
        
        # Turn count
        features.append(turn_count / 500.0)
        
        return np.array(features, dtype=np.float32)
    
    def get_neural_action(self, state_tensor):
        """Get action from neural networks if available"""
        if not self.models_loaded:
            return None, None, 0.0
        
        try:
            with torch.no_grad():
                state = torch.tensor(state_tensor, dtype=torch.float32).unsqueeze(0).to(self.device)
                q_values = self.q_network(state)
                policy, _ = self.policy_network(state)
                
                # Ensemble: combine Q-network and policy
                q_prob = torch.softmax(q_values, dim=1)[0]
                combined = 0.6 * q_prob + 0.4 * policy[0]
                
                action_id = combined.argmax().item()
                confidence = combined.max().item()
                
                return self.action_map[action_id], self.action_names[action_id], float(confidence)
        except Exception:
            return None, None, 0.0
    
    def _manhattan_distance(self, p1, p2):
        """Torus-aware Manhattan distance"""
        dx = abs(p1[0] - p2[0])
        dy = abs(p1[1] - p2[1])
        dx = min(dx, 20 - dx)
        dy = min(dy, 18 - dy)
        return dx + dy
    
    def flood_fill_space(self, start_pos, direction, my_trail, opp_trail, max_depth=80):
        """Calculate reachable open space using BFS"""
        dx, dy = direction.value
        next_pos = ((start_pos[0] + dx) % 20, (start_pos[1] + dy) % 18)
        
        if next_pos in my_trail or next_pos in opp_trail:
            return 0
        
        visited = set()
        queue = deque([next_pos])
        visited.add(next_pos)
        
        while queue and len(visited) < max_depth:
            pos = queue.popleft()
            
            for next_dir in [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]:
                nx, ny = next_dir.value
                neighbor = ((pos[0] + nx) % 20, (pos[1] + ny) % 18)
                
                if neighbor not in visited and neighbor not in my_trail and neighbor not in opp_trail:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return len(visited)
    
    def get_heuristic_action(self, current_pos, valid_directions, opponent_pos, 
                            my_trail, opp_trail, turn_count, my_length, opp_length):
        """Fallback heuristic-based move selection"""
        scored_moves = []
        
        for direction in valid_directions:
            dx, dy = direction.value
            new_pos = ((current_pos[0] + dx) % 20, (current_pos[1] + dy) % 18)
            
            if new_pos in my_trail or new_pos in opp_trail:
                continue
            
            # Space priority
            space = self.flood_fill_space(current_pos, direction, my_trail, opp_trail, max_depth=50)
            
            if space == 0:
                continue
            
            # Distance scoring
            dist_to_opp = self._manhattan_distance(new_pos, opponent_pos)
            
            # Base score
            score = space * 12
            
            # Phase-based strategy
            if turn_count < 50:
                score += dist_to_opp * 5
            elif turn_count < 200:
                if opp_length > my_length:
                    score += dist_to_opp * 4
                else:
                    score += space * 2
            else:
                score += space * 15
                score += dist_to_opp * 2
            
            scored_moves.append((score, direction, space))
        
        if scored_moves:
            scored_moves.sort(reverse=True, key=lambda x: x[0])
            return scored_moves[0][1]
        
        return valid_directions[0] if valid_directions else Direction.RIGHT


# ===========================
# GLOBAL EVALUATOR INSTANCE
# ===========================

evaluator = HybridMoveEvaluator()


# ===========================
# FLASK ENDPOINTS
# ===========================

def _update_local_game_from_post(data: dict):
    """Update local game state from judge's JSON payload."""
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


@app.route("/", methods=["GET"])
def info():
    """Health/info endpoint for judge connectivity."""
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME}), 200


@app.route("/send-state", methods=["POST"])
def receive_state():
    """Judge pushes game state; agent updates local representation."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "no json body"}), 400
    _update_local_game_from_post(data)
    return jsonify({"status": "state received"}), 200


@app.route("/send-move", methods=["GET"])
def send_move():
    """Judge requests the agent's move for current tick."""
    player_number = request.args.get("player_number", default=1, type=int)
    turn_count = request.args.get("turn_count", default=0, type=int)
    
    move_start = time.time()
    
    with game_lock:
        state = dict(LAST_POSTED_STATE)
        my_agent = GLOBAL_GAME.agent1 if player_number == 1 else GLOBAL_GAME.agent2
        opponent_agent = GLOBAL_GAME.agent2 if player_number == 1 else GLOBAL_GAME.agent1
        boosts_remaining = my_agent.boosts_remaining
        my_pos = my_agent.trail[-1] if my_agent.trail else (0, 0)
        opp_pos = opponent_agent.trail[-1] if opponent_agent.trail else (10, 10)
        my_direction = my_agent.direction
        my_length = my_agent.length
        opp_length = opponent_agent.length
        board = GLOBAL_GAME.board.grid
    
    # Valid directions
    all_directions = [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]
    valid_directions = [
        d for d in all_directions 
        if (d.value[0], d.value[1]) != (-my_direction.value[0], -my_direction.value[1])
    ]
    
    # Create trail sets for fast lookup
    my_trail = set(my_agent.trail) if my_agent.trail else set()
    opp_trail = set(opponent_agent.trail) if opponent_agent.trail else set()
    
    # Try neural network first if models are loaded
    best_direction = None
    if evaluator.models_loaded:
        state_tensor = evaluator.state_to_tensor(board, my_pos, opp_pos, my_length, opp_length, turn_count)
        neural_direction, neural_name, confidence = evaluator.get_neural_action(state_tensor)
        
        if neural_direction and confidence > 0.40 and neural_direction in valid_directions:
            best_direction = neural_direction
            move = neural_name
    
    # Fall back to heuristic if no RL decision
    if best_direction is None:
        best_direction = evaluator.get_heuristic_action(
            my_pos, valid_directions, opp_pos, my_trail, opp_trail,
            turn_count, my_length, opp_length
        )
        move = best_direction.name if best_direction else valid_directions[0].name
    
    # ===== INTELLIGENT BOOST STRATEGY =====
    use_boost = False
    if boosts_remaining > 0:
        reachable_space = evaluator.flood_fill_space(my_pos, best_direction, my_trail, opp_trail, max_depth=50)
        
        if turn_count < 50:
            use_boost = reachable_space < 20
        elif turn_count < 150:
            use_boost = (
                reachable_space < 40 and
                boosts_remaining > 1 and
                (my_length <= opp_length or reachable_space < 30)
            )
        else:
            use_boost = (boosts_remaining > 0 and reachable_space < 80)
    
    if use_boost:
        move = f"{move}:BOOST"
    
    elapsed = time.time() - move_start
    
    return jsonify({"move": move}), 200


@app.route("/end", methods=["POST"])
def end_game():
    """Judge notifies agent that match finished."""
    data = request.get_json()
    if data:
        _update_local_game_from_post(data)
    return jsonify({"status": "acknowledged"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5008"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)