import os
import uuid
import json
import numpy as np
from flask import Flask, request, jsonify
from threading import Lock
from collections import deque, defaultdict

from case_closed_game import Game, Direction, GameResult

# Flask API server setup
app = Flask(__name__)

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}

game_lock = Lock()
 
PARTICIPANT = "SmartParticipantX"
AGENT_NAME = "SmartAgentX"

class SmartAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=0.1):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.last_direction = None
        self.early_game_pattern = None
        self.pattern_index = 0
        self.previous_states = deque(maxlen=5)  # Track recent states
        self.opponent_patterns = defaultdict(int)  # Track opponent behavior
        self.load_q_table()
        
    def get_direction(self, pos1, pos2):
        """Calculate the direction from pos1 to pos2, considering board wrapping."""
        dx = (pos2[0] - pos1[0]) % 20  # Assuming board width is 20
        dy = (pos2[1] - pos1[1]) % 18  # Assuming board height is 18
        
        # Adjust for board wrapping
        if dx > 10:  # More than half the board width
            dx -= 20
        if dy > 9:   # More than half the board height
            dy -= 18
            
        # Determine primary direction
        if abs(dx) > abs(dy):
            return "RIGHT" if dx > 0 else "LEFT"
        else:
            return "DOWN" if dy > 0 else "UP"

    def analyze_winning_strategy(self, state, player_number):
        """Analyze the current state for winning opportunities."""
        board = state['board']
        width = len(board[0])
        height = len(board)
        my_trail = state[f'agent{player_number}_trail']
        other_trail = state[f'agent{3-player_number}_trail']
        
        if not my_trail or not other_trail:
            return []  # Return empty list instead of None to avoid type errors
            
        my_head = my_trail[-1]
        other_head = other_trail[-1]
        
        # Calculate key metrics
        my_length = len(my_trail)
        other_length = len(other_trail)
        length_advantage = my_length - other_length
        
        winning_moves = []
        directions = [(0, -1, "UP"), (0, 1, "DOWN"), (-1, 0, "LEFT"), (1, 0, "RIGHT")]
        
        for dx, dy, move in directions:
            new_x = (my_head[0] + dx) % width
            new_y = (my_head[1] + dy) % height
            
            if board[new_y][new_x] != 0:
                continue
                
            # Check if move can force opponent into a trap
            space_info = self.flood_fill(board, new_x, new_y, width, height)
            
            # Aggressive strategy when we have length advantage
            if length_advantage > 0:
                # Look for moves that can cut off opponent
                dist_to_opponent = abs((new_x - other_head[0]) % width) + abs((new_y - other_head[1]) % height)
                if dist_to_opponent <= 3:
                    # Check if we can restrict opponent's movement
                    opponent_space = sum(1 for dx2, dy2, _ in directions
                                    if board[(other_head[1] + dy2) % height][(other_head[0] + dx2) % width] == 0)
                    if opponent_space <= 2:  # Opponent has limited options
                        winning_moves.append((move, 2.0))  # High priority move
                
                # Look for moves that claim large territories
                if space_info['space'] > 20 and not space_info['is_corridor']:
                    winning_moves.append((move, 1.5))
            
            # Defensive strategy when at disadvantage
            else:
                # Look for moves that maintain escape routes
                if space_info['space'] > 15 and space_info['escape_routes'] >= 2:
                    winning_moves.append((move, 1.0))
                    
                # Look for moves that can potentially trap opponent
                if dist_to_opponent <= 4:
                    trap_potential = self.detect_traps(board, other_head[0], other_head[1], width, height)
                    if trap_potential['trap_score'] > 1:
                        winning_moves.append((move, 0.8))
        
        return winning_moves

    def detect_traps(self, board, x, y, width, height, depth=4):
        """Detect if a move leads to a potential trap."""
        visited = set()
        escape_routes = 0
        dead_ends = 0
        
        def check_path(curr_x, curr_y, curr_depth):
            if curr_depth >= depth:
                return True  # Path leads to open space
            
            if (curr_x, curr_y) in visited or board[curr_y][curr_x] != 0:
                return False
                
            visited.add((curr_x, curr_y))
            
            # Count available directions
            exits = 0
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                next_x = (curr_x + dx) % width
                next_y = (curr_y + dy) % height
                if board[next_y][next_x] == 0 and check_path(next_x, next_y, curr_depth + 1):
                    exits += 1
            
            if exits == 0:
                nonlocal dead_ends
                dead_ends += 1
            elif exits > 1:
                nonlocal escape_routes
                escape_routes += 1
                
            return exits > 0
            
        check_path(x, y, 0)
        
        trap_score = dead_ends - escape_routes
        return {
            'is_trap': trap_score > 2,
            'trap_score': trap_score,
            'escape_routes': escape_routes
        }
        
    def predict_opponent_move(self, state, player_number):
        """Advanced opponent move prediction with strategic analysis."""
        other_trail = state[f'agent{3-player_number}_trail']
        if len(other_trail) < 3:
            return None
            
        board = state['board']
        width = len(board[0])
        height = len(board)
        other_head = other_trail[-1]
        
        # Analyze opponent's movement history
        last_moves = []
        for i in range(len(other_trail) - 1):
            curr = other_trail[i]
            next_pos = other_trail[i + 1]
            dx = (next_pos[0] - curr[0]) % width
            dy = (next_pos[1] - curr[1]) % height
            if dx == 1: last_moves.append("RIGHT")
            elif dx == -1: last_moves.append("LEFT")
            elif dy == 1: last_moves.append("DOWN")
            elif dy == -1: last_moves.append("UP")
        
        # Pattern recognition with weights
        move_weights = {"UP": 0.0, "DOWN": 0.0, "LEFT": 0.0, "RIGHT": 0.0}
        
        # Historical pattern analysis
        if len(last_moves) >= 3:
            pattern = tuple(last_moves[-3:])
            self.opponent_patterns[pattern] += 1
            
            for stored_pattern, count in self.opponent_patterns.items():
                if stored_pattern[:-1] == pattern[1:]:
                    move_weights[stored_pattern[-1]] += count * 0.5
        
        # Strategic position analysis
        directions = [(0, -1, "UP"), (0, 1, "DOWN"), (-1, 0, "LEFT"), (1, 0, "RIGHT")]
        
        for dx, dy, move in directions:
            new_x = (other_head[0] + dx) % width
            new_y = (other_head[1] + dy) % height
            
            if board[new_y][new_x] == 0:  # Valid move
                # Check available space
                space_info = self.flood_fill(board, new_x, new_y, width, height)
                move_weights[move] += space_info['space'] * 0.1
                
                # Check if move leads to our trail
                my_trail = state[f'agent{player_number}_trail']
                if my_trail:
                    my_head = my_trail[-1]
                    dist_to_me = abs((new_x - my_head[0]) % width) + abs((new_y - my_head[1]) % height)
                    
                    # If opponent has longer trail, they might try to force a collision
                    if len(other_trail) > len(my_trail):
                        move_weights[move] += (5 - dist_to_me) * 0.5 if dist_to_me < 5 else 0
                    else:
                        move_weights[move] -= (3 - dist_to_me) * 0.5 if dist_to_me < 3 else 0
                        
                # Avoid traps
                trap_info = self.detect_traps(board, new_x, new_y, width, height)
                if trap_info['is_trap']:
                    move_weights[move] -= trap_info['trap_score'] * 0.3
        
        # Return move with highest weight
        if move_weights:
            return max(move_weights.items(), key=lambda x: x[1])[0]
        return None
    def initialize_early_game_pattern(self, start_pos, player_number):
        """Initialize optimal early game pattern based on starting position."""
        # Define patterns for different quadrants to quickly claim territory
        width, height = 20, 18
        x, y = start_pos
        
        if x < width // 2:
            if y < height // 2:
                # Top-left quadrant
                self.early_game_pattern = ["RIGHT", "DOWN", "LEFT", "DOWN"] * 2
            else:
                # Bottom-left quadrant
                self.early_game_pattern = ["RIGHT", "UP", "LEFT", "UP"] * 2
        else:
            if y < height // 2:
                # Top-right quadrant
                self.early_game_pattern = ["LEFT", "DOWN", "RIGHT", "DOWN"] * 2
            else:
                # Bottom-right quadrant
                self.early_game_pattern = ["LEFT", "UP", "RIGHT", "UP"] * 2
        
        # Adjust pattern based on player number to avoid immediate conflicts
        if player_number == 2:
            self.early_game_pattern = self.early_game_pattern[2:] + self.early_game_pattern[:2]
        
    def flood_fill(self, board, x, y, width, height, visited=None, max_depth=50):
        """Enhanced flood fill with territory analysis and depth limiting."""
        if visited is None:
            visited = set()
        
        # Use queue for iterative flood fill (more efficient than recursion)
        queue = [(x, y, 0)]  # (x, y, depth)
        space = 0
        max_width = 0
        edge_count = 0
        
        while queue and space < max_depth:
            curr_x, curr_y, depth = queue.pop(0)
            
            if (curr_x, curr_y) in visited or board[curr_y][curr_x] != 0:
                continue
                
            visited.add((curr_x, curr_y))
            space += 1
            
            # Track maximum width (useful for corridor detection)
            width_at_depth = sum(1 for vx, vy in visited if vy == curr_y)
            max_width = max(max_width, width_at_depth)
            
            # Count edges (spaces next to walls/trails)
            edge_neighbors = 0
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                next_x = (curr_x + dx) % width
                next_y = (curr_y + dy) % height
                if board[next_y][next_x] != 0:
                    edge_neighbors += 1
            if edge_neighbors > 0:
                edge_count += 1
            
            # Add neighbors to queue if within depth limit
            if depth < max_depth:
                for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    next_x = (curr_x + dx) % width
                    next_y = (curr_y + dy) % height
                    if (next_x, next_y) not in visited and board[next_y][next_x] == 0:
                        queue.append((next_x, next_y, depth + 1))
        
        # Calculate space quality metrics
        is_corridor = max_width <= 2 and space > 3  # Narrow passages
        edge_density = edge_count / space if space > 0 else 1
        
        return {
            'space': space,
            'is_corridor': is_corridor,
            'edge_density': edge_density,
            'max_width': max_width
        }

    def load_q_table(self, filename=None):
        """Load Q-table if it exists."""
        if filename is None:
            filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'player_utils', 'medhanshrajdeo', 'q_table.json')
            filename = os.path.abspath(filename)
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
                for state, actions in data.items():
                    for action, value in actions.items():
                        self.q_table[state][action] = value
        except FileNotFoundError:
            print("No existing Q-table found, starting fresh")

    def save_q_table(self, filename=None):
        """Save Q-table to file."""
        if filename is None:
            filename = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'player_utils', 'medhanshrajdeo', 'q_table.json')
            filename = os.path.abspath(filename)
        with open(filename, 'w') as f:
            # Convert defaultdict to regular dict for JSON serialization
            q_table_dict = {k: dict(v) for k, v in self.q_table.items()}
            json.dump(q_table_dict, f)

    def get_state_key(self, state, player_number):
        """Advanced state representation with strategic features."""
        board = state['board']
        my_trail = state[f'agent{player_number}_trail']
        other_trail = state[f'agent{3-player_number}_trail']
        
        if not my_trail:
            return 'INITIAL'

        head = my_trail[-1]
        height = len(board)
        width = len(board[0])
        turn_count = state['turn_count']
        
        # Initialize early game pattern if needed
        if turn_count <= 1 and not self.early_game_pattern:
            self.initialize_early_game_pattern(head, player_number)

        # Get surrounding cells and analyze spaces
        surroundings = []
        space_analysis = []
        directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        
        for dx, dy in directions:
            new_x = (head[0] + dx) % width
            new_y = (head[1] + dy) % height
            cell_state = board[new_y][new_x]
            surroundings.append(1 if cell_state != 0 else 0)
            
            if cell_state == 0:
                analysis = self.flood_fill(board, new_x, new_y, width, height)
                
                # Create sophisticated space evaluation
                if analysis['is_corridor']:
                    space_category = f"C{min(analysis['space'], 9)}"  # Corridor with length
                else:
                    if analysis['space'] <= 10:
                        space_category = f"S{analysis['edge_density']:.1f}"
                    elif analysis['space'] <= 30:
                        space_category = f"M{analysis['edge_density']:.1f}"
                    else:
                        space_category = f"L{analysis['edge_density']:.1f}"
            else:
                space_category = 'X'
                
            space_analysis.append(space_category)
            
        # Analyze relative positioning and control
        control_score = 0
        if my_trail and other_trail:
            my_head = my_trail[-1]
            other_head = other_trail[-1]
            
            # Calculate trail lengths and position advantages
            my_length = len(my_trail)
            other_length = len(other_trail)
            length_advantage = my_length - other_length
            
            # Calculate territory control
            my_space = sum(1 for x in range(width) for y in range(height) 
                         if board[y][x] == player_number)
            other_space = sum(1 for x in range(width) for y in range(height) 
                            if board[y][x] == 3-player_number)
            territory_control = my_space - other_space
            
            # Evaluate tactical position
            dx = (other_head[0] - my_head[0]) % width
            dy = (other_head[1] - my_head[1]) % height
            dist_x = min(dx, width - dx)
            dist_y = min(dy, height - dy)
            manhattan_dist = dist_x + dist_y
            
            if manhattan_dist <= 2:
                position = 'combat'
                if length_advantage > 0:
                    control_score = 2  # We have advantage in close combat
                elif length_advantage < 0:
                    control_score = -2  # Dangerous situation
            elif manhattan_dist <= 5:
                position = 'near'
                control_score = 1 if length_advantage > 0 else -1
            else:
                position = 'far'
                control_score = 0
        
        # Game phase determination
        if turn_count < 50:
            phase = 'early'
        elif turn_count < 200:
            phase = 'mid'
        elif turn_count < 400:
            phase = 'late'
        else:
            phase = 'final'
            
        # Strategic state composition
        boost_state = f"B{state[f'agent{player_number}_boosts']}"
        territory = f"C{control_score}"
        
        return f"{tuple(surroundings)}:{tuple(space_analysis)}:{phase}:{territory}:{boost_state}"

    def choose_action(self, state, player_number):
        """Advanced action selection with winning strategies."""
        turn_count = state['turn_count']
        
        # Early game pattern execution (first 8 turns)
        if turn_count < 8 and self.early_game_pattern:
            move = self.early_game_pattern[self.pattern_index]
            self.pattern_index = (self.pattern_index + 1) % len(self.early_game_pattern)
            # Use boost strategically in early game
            if state[f'agent{player_number}_boosts'] > 0:
                if turn_count in [1, 3, 5]:  # Use boosts on specific turns for optimal territory claim
                    return f"{move}:BOOST"
            return move
            
        state_key = self.get_state_key(state, player_number)
        
        # Parse enhanced state information
        components = state_key.split(':')
        surroundings = eval(components[0])  # Convert string tuple back to tuple
        space_analysis = eval(components[1]) if len(components) > 1 else None
        phase = components[2] if len(components) > 2 else 'mid'
        territory = components[3] if len(components) > 3 else 'C0'
        control_score = int(territory[1]) if len(territory) > 1 else 0
            
        # Get current state information
        board = state['board']
        my_trail = state[f'agent{player_number}_trail']
        other_trail = state[f'agent{3-player_number}_trail']
        head = my_trail[-1] if my_trail else (0, 0)
        width = len(board[0])
        height = len(board)
        
        # Define possible moves
        directions = ["UP", "RIGHT", "DOWN", "LEFT"]
        direction_map = {"UP": (0, -1), "RIGHT": (1, 0), "DOWN": (0, 1), "LEFT": (-1, 0)}
        
        # Analyze each possible move
        valid_moves = []
        move_scores = {}
        
        for move in directions:
            dx, dy = direction_map[move]
            new_x = (head[0] + dx) % width
            new_y = (head[1] + dy) % height
            
            if board[new_y][new_x] == 0:  # Valid move
                valid_moves.append(move)
                
                # Get space analysis for this direction
                dir_idx = directions.index(move)
                space_info = space_analysis[dir_idx]
                
                # Base score from Q-learning
                base_score = self.q_table[state_key].get(move, 0)
                
                # Strategic scoring
                strategic_score = 0
                
                # Space quality evaluation with path analysis
                if space_info.startswith('L'):  # Large space
                    strategic_score += 3
                elif space_info.startswith('M'):  # Medium space
                    strategic_score += 2
                elif space_info.startswith('C'):  # Corridor
                    # Heavily penalize corridors that might trap us
                    if self.last_direction == move:  # Moving in same direction
                        consecutive_same_dir = 0
                        for i in range(len(my_trail)-1, 0, -1):
                            if self.get_direction(my_trail[i], my_trail[i-1]) != self.last_direction:
                                break
                            consecutive_same_dir += 1
                            
                        if consecutive_same_dir >= 3:  # If we've moved in the same direction 3+ times
                            strategic_score -= 5  # Heavy penalty to encourage direction change
        
        # Check if we're moving alongside our own trail
                        # Check if we're moving alongside our own trail
                        trail_grid = [[0 for _ in range(width)] for _ in range(height)]
                        for x, y in my_trail:
                            trail_grid[y][x] = 1
                            
                        next_x = (head[0] + direction_map[move][0]) % width
                        next_y = (head[1] + direction_map[move][1]) % height
                        parallel_trails = 0
                        
                        # Check cells parallel to movement direction
                        for offset in [-1, 1]:
                            if move in ['UP', 'DOWN']:
                                check_x = (next_x + offset) % width
                                if trail_grid[next_y][check_x] == 1:
                                    parallel_trails += 1
                            else:  # LEFT or RIGHT
                                check_y = (next_y + offset) % height
                                if trail_grid[check_y][next_x] == 1:
                                    parallel_trails += 1
                                    
                        if parallel_trails > 0:
                            strategic_score -= parallel_trails * 2  # Penalize moving alongside our trail                # Territory control considerations
                if control_score > 0:  # We have advantage
                    if phase in ['late', 'final']:
                        strategic_score *= 1.5  # Be more aggressive late game
                elif control_score < 0:  # We're at disadvantage
                    strategic_score *= 0.7  # Be more cautious
                
                # Avoid move that leads to immediate danger
                if other_trail:
                    other_head = other_trail[-1]
                    next_pos = ((head[0] + dx) % width, (head[1] + dy) % height)
                    manhattan_dist = (abs((other_head[0] - next_pos[0]) % width) +
                                   abs((other_head[1] - next_pos[1]) % height))
                    
                    if manhattan_dist <= 1 and len(other_trail) >= len(my_trail):
                        strategic_score -= 5  # Heavy penalty for dangerous moves
                
                # Combine scores with phase-dependent weights
                if phase == 'early':
                    move_scores[move] = 0.3 * base_score + 0.7 * strategic_score
                elif phase == 'mid':
                    move_scores[move] = 0.5 * base_score + 0.5 * strategic_score
                else:  # late or final
                    move_scores[move] = 0.7 * base_score + 0.3 * strategic_score
        
                # Choose the best move
        if not valid_moves:
            # If no valid moves found, choose based on least resistance
            chosen_move = "UP"  # Default direction
            min_resistance = float('inf')
            for move in directions:
                dx, dy = direction_map[move]
                new_x = (head[0] + dx) % width
                new_y = (head[1] + dy) % height
                resistance = sum(1 for x, y in my_trail if (x, y) == (new_x, new_y))
                if resistance < min_resistance:
                    min_resistance = resistance
                    chosen_move = move
        else:
            # Exploration vs exploitation with dynamic epsilon
            if np.random.random() < self.epsilon * (0.5 if phase == 'late' else 1.0):
                chosen_move = np.random.choice(valid_moves)
            else:
                # Ensure move_scores is not empty
                if move_scores:
                    chosen_move = max(move_scores.items(), key=lambda x: x[1])[0]
                else:
                    chosen_move = np.random.choice(valid_moves)        # Smart boost usage
        use_boost = False
        boosts_remaining = state[f'agent{player_number}_boosts']
        
        if boosts_remaining > 0:
            if phase == 'early':
                # Use boost to claim territory quickly
                use_boost = True if turn_count < 20 else False
            elif phase in ['mid', 'late']:
                # Enhanced tactical boost usage
                predicted_opponent_move = self.predict_opponent_move(state, player_number)
                
                if control_score > 0:
                    # Offensive boost use
                    if move_scores.get(chosen_move, 0) > 2:
                        # Check if this creates a good offensive position
                        next_x = (head[0] + direction_map[chosen_move][0]) % width
                        next_y = (head[1] + direction_map[chosen_move][1]) % height
                        if not self.detect_traps(board, next_x, next_y, width, height)['is_trap']:
                            use_boost = True
                            
                elif control_score < 0:
                    # Defensive boost use
                    if manhattan_dist <= 3:
                        # Emergency escape, but check if escape route is safe
                        next_x = (head[0] + direction_map[chosen_move][0]) % width
                        next_y = (head[1] + direction_map[chosen_move][1]) % height
                        trap_info = self.detect_traps(board, next_x, next_y, width, height)
                        if not trap_info['is_trap'] and trap_info['escape_routes'] >= 2:
                            use_boost = True
                            
                    # Counter opponent's predicted move
                    elif predicted_opponent_move:
                        predicted_x = (other_head[0] + direction_map[predicted_opponent_move][0]) % width
                        predicted_y = (other_head[1] + direction_map[predicted_opponent_move][1]) % height
                        if board[predicted_y][predicted_x] == 0:  # If prediction is to empty space
                            # Use boost to counter if it gives us advantage
                            if len(my_trail) > len(other_trail):
                                use_boost = True
            elif phase == 'final':
                # Use remaining boosts aggressively
                use_boost = True if move_scores.get(chosen_move, 0) > 1 else False
        
        # Remember last direction for pattern recognition
        self.last_direction = chosen_move
        return f"{chosen_move}:BOOST" if use_boost else chosen_move

    def learn(self, state, action, reward, next_state, player_number):
        """Enhanced learning with sophisticated reward shaping and competitive strategies."""
        state_key = self.get_state_key(state, player_number)
        next_state_key = self.get_state_key(next_state, player_number)
        
        # Store state for pattern analysis
        self.previous_states.append(state_key)
        
        # Remove :BOOST from action if present
        action = action.split(':')[0]
        
        # Calculate sophisticated reward
        shaped_reward = reward  # Base reward from game outcome
        
        if next_state:  # If not terminal state
            # Territory control with exponential scaling
            my_space = sum(1 for row in next_state['board'] 
                         for cell in row if cell == player_number)
            other_space = sum(1 for row in next_state['board'] 
                            for cell in row if cell == 3-player_number)
            territory_diff = my_space - other_space
            territory_reward = np.sign(territory_diff) * (abs(territory_diff) ** 1.5) * 0.1
            shaped_reward += territory_reward
            
            # Progressive survival reward (rewards more for surviving with advantage)
            turn_count = next_state['turn_count']
            if turn_count < 100:
                survival_factor = 0.5  # Early game survival
            elif turn_count < 300:
                survival_factor = 1.0  # Mid game survival
            else:
                survival_factor = 1.5  # Late game survival
            
            my_length = len(next_state[f'agent{player_number}_trail'])
            other_length = len(next_state[f'agent{3-player_number}_trail'])
            length_diff = my_length - other_length
            
            # Combine survival and length advantage
            if length_diff > 0:
                shaped_reward += survival_factor * (1 + length_diff * 0.3)
            
            # Space quality reward
            components = next_state_key.split(':')
            if len(components) > 1:
                space_analysis = eval(components[1])
                large_spaces = sum(1 for s in space_analysis if s.startswith('L'))
                shaped_reward += large_spaces * 0.3  # Bonus for having access to large spaces
        
        # Penalty for repetitive patterns (encourage exploration)
        if len(self.previous_states) >= 3:
            last_three = tuple(list(self.previous_states)[-3:])
            if last_three[0] == last_three[1] == last_three[2]:
                shaped_reward -= 1.0  # Penalty for repeating same state
        
        # Get max Q-value for next state with double Q-learning
        next_max_q = max(self.q_table[next_state_key].values()) if self.q_table[next_state_key] else 0
        
        # Update Q-value with shaped reward
        current_q = self.q_table[state_key][action]
        new_q = current_q + self.learning_rate * (shaped_reward + self.discount_factor * next_max_q - current_q)
        
        # Clamp Q-value to reasonable range
        new_q = max(-100, min(100, new_q))  # Prevent extreme values
        
        self.q_table[state_key][action] = new_q

# Create global agent instance
SMART_AGENT = SmartAgent()

def log_result(result_name, log_path=None):
    """Log game result and save learning progress."""
    if log_path is None:
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'player_utils', 'medhanshrajdeo', 'rl_log.jsonl')
        log_path = os.path.abspath(log_path)
    # Log the result
    entry = {"result": result_name}
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    
    # Save Q-table after each game
    try:
        SMART_AGENT.save_q_table()
    except:
        pass  # In case SMART_AGENT is not initialized yet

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


import json
import os
import random

def log_experience(state, move, log_path=None):
    """Enhanced logging with detailed metrics."""
    if log_path is None:
        log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'player_utils', 'medhanshrajdeo', 'rl_log.jsonl')
        log_path = os.path.abspath(log_path)
    # Calculate territory control
    board = state['board']
    player_number = state.get('player_number', 1)
    my_cells = sum(1 for row in board for cell in row if cell == player_number)
    total_cells = len(board) * len(board[0])
    territory_control = my_cells / total_cells if total_cells > 0 else 0
    
    # Track boost usage
    is_boost = ":BOOST" in move
    my_boosts = state[f'agent{player_number}_boosts']
    boosts_used = 3 - my_boosts
    
    # Calculate trail lengths
    my_trail = state[f'agent{player_number}_trail']
    other_trail = state[f'agent{3-player_number}_trail']
    trail_length_diff = len(my_trail) - len(other_trail) if my_trail and other_trail else 0
    
    entry = {
        "state": state,
        "move": move,
        "territory_control": territory_control,
        "boosts_used": boosts_used,
        "trail_length_diff": trail_length_diff,
        "turn_count": state.get('turn_count', 0)
    }
    
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

@app.route("/send-move", methods=["GET"])
def send_move():
    """
    Judge calls this (GET) to request the agent's move for the current tick.
    Return format: {"move": "DIRECTION"} or {"move": "DIRECTION:BOOST"}
    """
    player_number = request.args.get("player_number", default=1, type=int)
    with game_lock:
        try:
            state = dict(LAST_POSTED_STATE)
            state['player_number'] = player_number
            
            # Validate state has required fields
            required_fields = ['board', f'agent{player_number}_trail', f'agent{player_number}_boosts']
            if not all(field in state for field in required_fields):
                # If state is invalid, return a safe move
                return jsonify({"move": "UP"}), 200
            
            # Get move from smart agent
            move = SMART_AGENT.choose_action(state, player_number)
            
            # Validate move format
            if move and isinstance(move, str):
                direction = move.split(':')[0]
                if direction in ["UP", "DOWN", "LEFT", "RIGHT"]:
                    # Save state and move for learning in end_game
                    LAST_POSTED_STATE['last_state'] = state
                    LAST_POSTED_STATE['last_move'] = move
                    
                    # Log the experience
                    log_experience(state, move)
                    return jsonify({"move": move}), 200
            
            # If move is invalid, return a safe move
            return jsonify({"move": "UP"}), 200
        except Exception as e:
            print(f"Error in send_move: {str(e)}")
            # Return a safe default move in case of any error
            return jsonify({"move": "UP"}), 200

    return jsonify({"move": move}), 200




@app.route("/end", methods=["POST"])
def end_game():
    """Judge notifies agent that the match finished and provides final state."""
    data = request.get_json()
    if data:
        _update_local_game_from_post(data)
        
        # Store the previous state and move before updating
        last_state = dict(LAST_POSTED_STATE)
        player_number = last_state.get('player_number', 1)
        
        # Determine game result
        result_name = "UNKNOWN"
        if "result" in data:
            result_name = str(data.get("result"))
        elif isinstance(data.get("result"), str):
            result_name = data.get("result")
        else:
            # Determine result based on game state
            if data.get("agent1_alive", False) and not data.get("agent2_alive", False):
                result_name = "AGENT1_WIN"
            elif not data.get("agent1_alive", False) and data.get("agent2_alive", False):
                result_name = "AGENT2_WIN"
            else:
                result_name = "DRAW"
        
        # Calculate reward based on result and player number
        reward = 0
        if player_number == 1:
            if result_name == "AGENT1_WIN":
                reward = 100
            elif result_name == "AGENT2_WIN":
                reward = -100
        else:
            if result_name == "AGENT2_WIN":
                reward = 100
            elif result_name == "AGENT1_WIN":
                reward = -100
        if result_name == "DRAW":
            reward = 0
        
        # Update Q-values with final state
        if hasattr(SMART_AGENT, 'learn'):
            last_move = LAST_POSTED_STATE.get('last_move', '')
            if last_state and last_move:
                SMART_AGENT.learn(last_state, last_move, reward, data, player_number)
        
        # Log the result
        log_result(result_name)
        
    return jsonify({"status": "acknowledged"}), 200



if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5008"))
    app.run(host="0.0.0.0", port=port, debug=True)