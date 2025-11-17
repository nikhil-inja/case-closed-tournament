import aiohttp
import asyncio
import sys
import time
import os
import json
import argparse
from case_closed_game import Game, Direction, GameResult
import random

# Enable ANSI color support on Windows
if sys.platform == "win32":
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)

# ANSI color codes for terminal output
class Colors:
    RED = '\033[91m'
    BLUE = '\033[94m'
    LIGHT_RED = '\033[38;5;210m'
    LIGHT_BLUE = '\033[38;5;117m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

class RandomPlayer:
    def __init__(self, player_id=1):
        self.player_id = player_id
    
    def get_possible_moves(self):
        return [Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT]
        
    def get_best_move(self):
        possible_moves = self.get_possible_moves()
        return random.choice(possible_moves)

TIMEOUT = 4.5

class PlayerAgent:
    def __init__(self, participant, agent_name):
        self.participant = participant
        self.agent_name = agent_name
        self.latency = None

class Judge:
    def __init__(self, p1_url, p2_url, game_id=None, tournament_mode=False, silent=False):
        self.p1_url = p1_url
        self.p2_url = p2_url
        self.game = Game()
        self.p1_agent = None
        self.p2_agent = None
        self.game_str = ""
        self.session = None
        self.game_id = game_id or "game"
        self.tournament_mode = tournament_mode
        self.silent = silent
    
    def log(self, message):
        """Print message only if not in silent mode."""
        if not self.silent:
            print(message)
    
    def emit_json(self, data):
        """Emit JSON to stdout for tournament engine to capture."""
        if self.tournament_mode:
            print(json.dumps(data), flush=True)
    
    def display_colored_board(self):
        """Display board with colored directional arrows for each agent."""
        if self.silent:
            return
            
        board = self.game.board
        
        agent1_dir_map = self._build_direction_map(self.game.agent1.get_trail_positions())
        agent2_dir_map = self._build_direction_map(self.game.agent2.get_trail_positions())
        
        agent1_trail = list(self.game.agent1.get_trail_positions())
        agent2_trail = list(self.game.agent2.get_trail_positions())
        agent1_head = agent1_trail[-1] if agent1_trail else None
        agent2_head = agent2_trail[-1] if agent2_trail else None
        
        arrow_map = {
            (0, -1): "↑",
            (0, 1): "↓",
            (-1, 0): "←",
            (1, 0): "→",
        }
        
        board_str = ""
        for y in range(board.height):
            for x in range(board.width):
                pos = (x, y)
                if pos == agent1_head:
                    board_str += f"{Colors.LIGHT_RED}{Colors.BOLD}H{Colors.RESET} "
                elif pos == agent2_head:
                    board_str += f"{Colors.LIGHT_BLUE}{Colors.BOLD}H{Colors.RESET} "
                elif pos in agent1_dir_map:
                    direction = agent1_dir_map[pos]
                    arrow = arrow_map.get(direction, "●")
                    board_str += f"{Colors.RED}{Colors.BOLD}{arrow}{Colors.RESET} "
                elif pos in agent2_dir_map:
                    direction = agent2_dir_map[pos]
                    arrow = arrow_map.get(direction, "●")
                    board_str += f"{Colors.BLUE}{Colors.BOLD}{arrow}{Colors.RESET} "
                else:
                    board_str += ". "
            board_str += "\n"
        
        print(board_str, end="")
    
    def _build_direction_map(self, trail_positions):
        """Build a map of position -> direction for a trail."""
        direction_map = {}
        trail = list(trail_positions)
        
        if len(trail) < 2:
            return direction_map
        
        board = self.game.board
        
        for i in range(len(trail) - 1):
            curr_pos = trail[i]
            next_pos = trail[i + 1]
            
            dx = next_pos[0] - curr_pos[0]
            dy = next_pos[1] - curr_pos[1]
            
            if abs(dx) > board.width // 2:
                dx = -1 if dx > 0 else 1
            if abs(dy) > board.height // 2:
                dy = -1 if dy > 0 else 1
            
            if dx != 0:
                dx = dx // abs(dx)
            if dy != 0:
                dy = dy // abs(dy)
            
            direction_map[curr_pos] = (dx, dy)
        
        if len(trail) >= 2:
            direction_map[trail[-1]] = direction_map[trail[-2]]
        
        return direction_map
    
    def emit_turn_state(self):
        """Emit current game state as JSON for tournament mode."""
        if not self.tournament_mode:
            return
        
        agent1_trail = list(self.game.agent1.get_trail_positions())
        agent2_trail = list(self.game.agent2.get_trail_positions())
        
        state = {
            "type": "turn",
            "game_id": self.game_id,
            "turn": self.game.turns,
            "board": self.game.board.grid,
            "agent1": {
                "name": self.p1_agent.agent_name if self.p1_agent else "Agent1",
                "participant": self.p1_agent.participant if self.p1_agent else "Unknown",
                "trail_length": self.game.agent1.length,
                "boosts": self.game.agent1.boosts_remaining,
                "alive": self.game.agent1.alive,
                "head": agent1_trail[-1] if agent1_trail else None
            },
            "agent2": {
                "name": self.p2_agent.agent_name if self.p2_agent else "Agent2",
                "participant": self.p2_agent.participant if self.p2_agent else "Unknown",
                "trail_length": self.game.agent2.length,
                "boosts": self.game.agent2.boosts_remaining,
                "alive": self.game.agent2.alive,
                "head": agent2_trail[-1] if agent2_trail else None
            }
        }
        
        self.emit_json(state)
    
    async def create_session(self):
        connector = aiohttp.TCPConnector(
            limit=10,
            limit_per_host=5,
            ttl_dns_cache=300,
            keepalive_timeout=30,
        )
        
        timeout = aiohttp.ClientTimeout(total=TIMEOUT, connect=2, sock_read=TIMEOUT)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            connector_owner=True
        )
    
    async def close_session(self):
        if self.session:
            await self.session.close()

    async def check_latency_single(self, url, player_num):
        try:
            start_time = time.time()
            async with self.session.get(url) as response:
                end_time = time.time()
                
                if response.status == 200:
                    data = await response.json()
                    agent = PlayerAgent(
                        data.get("participant", f"Participant{player_num}"), 
                        data.get("agent_name", f"Agent{player_num}")
                    )
                    agent.latency = (end_time - start_time)
                    return agent
                else:
                    return None
                    
        except (aiohttp.ClientError, asyncio.TimeoutError, Exception):
            return None

    async def check_latency(self):
        p1_task = self.check_latency_single(self.p1_url, 1)
        p2_task = self.check_latency_single(self.p2_url, 2)
        
        results = await asyncio.gather(p1_task, p2_task, return_exceptions=True)
        
        self.p1_agent = results[0] if not isinstance(results[0], Exception) and results[0] else None
        self.p2_agent = results[1] if not isinstance(results[1], Exception) and results[1] else None
        
        return self.p1_agent is not None and self.p2_agent is not None

    async def send_state_single(self, player_num):
        url = self.p1_url if player_num == 1 else self.p2_url
        
        state_data = {
            "board": self.game.board.grid,
            "agent1_trail": self.game.agent1.get_trail_positions(),
            "agent2_trail": self.game.agent2.get_trail_positions(),
            "agent1_length": self.game.agent1.length,
            "agent2_length": self.game.agent2.length,
            "agent1_alive": self.game.agent1.alive,
            "agent2_alive": self.game.agent2.alive,
            "agent1_boosts": self.game.agent1.boosts_remaining,
            "agent2_boosts": self.game.agent2.boosts_remaining,
            "turn_count": self.game.turns,
            "player_number": player_num,
        }
        
        try:
            async with self.session.post(f"{url}/send-state", json=state_data, timeout=aiohttp.ClientTimeout(total=5)) as response:
                if response.status != 200:
                    self.log(f"  Player {player_num} returned status {response.status}")
                    return False
                return True
        except asyncio.TimeoutError:
            self.log(f"  Player {player_num} timed out (>5s)")
            return False
        except aiohttp.ClientError as e:
            self.log(f"  Player {player_num} connection error: {e}")
            return False
        except Exception as e:
            self.log(f"  Player {player_num} error: {e}")
            return False
    
    async def send_state(self, player_num):
        return await self.send_state_single(player_num)
    
    async def send_state_both(self):
        results = await asyncio.gather(
            self.send_state_single(1),
            self.send_state_single(2),
            return_exceptions=True
        )
        return all(r is True for r in results if not isinstance(r, Exception))

    async def get_move(self, player_num, attempt_number, random_moves_left):
        url = self.p1_url if player_num == 1 else self.p2_url
        
        params = {
            "player_number": player_num,
            "attempt_number": attempt_number,
            "random_moves_left": random_moves_left,
            "turn_count": self.game.turns,
        }
        
        try:
            start_time = time.time()
            async with self.session.get(f"{url}/send-move", params=params) as response:
                end_time = time.time()
                
                if player_num == 1:
                    self.p1_agent.latency = (end_time - start_time)
                else:
                    self.p2_agent.latency = (end_time - start_time)
                
                if response.status == 200:
                    move_data = await response.json()
                    return move_data.get('move')
                else:
                    return None
                    
        except (aiohttp.ClientError, asyncio.TimeoutError, Exception):
            return None

    async def end_game(self, result):
        end_data = {
            "board": self.game.board.grid,
            "agent1_trail": self.game.agent1.get_trail_positions(),
            "agent2_trail": self.game.agent2.get_trail_positions(),
            "agent1_length": self.game.agent1.length,
            "agent2_length": self.game.agent2.length,
            "agent1_alive": self.game.agent1.alive,
            "agent2_alive": self.game.agent2.alive,
            "agent1_boosts": self.game.agent1.boosts_remaining,
            "agent2_boosts": self.game.agent2.boosts_remaining,
            "turn_count": self.game.turns,
            "result": result.name if isinstance(result, GameResult) else str(result),
        }
        
        # Emit final result in tournament mode
        if self.tournament_mode:
            result_data = {
                "type": "result",
                "game_id": self.game_id,
                "winner": result.name if isinstance(result, GameResult) else str(result),
                "agent1_name": self.p1_agent.agent_name if self.p1_agent else "Agent1",
                "agent2_name": self.p2_agent.agent_name if self.p2_agent else "Agent2",
                "turns": self.game.turns,
                "agent1_length": self.game.agent1.length,
                "agent2_length": self.game.agent2.length
            }
            self.emit_json(result_data)
        
        async def notify_player(url):
            try:
                async with self.session.post(f"{url}/end", json=end_data) as response:
                    return response.status == 200
            except (aiohttp.ClientError, asyncio.TimeoutError, Exception):
                return False
        
        await asyncio.gather(
            notify_player(self.p1_url),
            notify_player(self.p2_url),
            return_exceptions=True
        )
        
        if isinstance(result, GameResult):
            if result == GameResult.AGENT1_WIN:
                self.log(f"{Colors.RED}Winner: Agent 1 ({self.p1_agent.agent_name}){Colors.RESET}")
            elif result == GameResult.AGENT2_WIN:
                self.log(f"{Colors.BLUE}Winner: Agent 2 ({self.p2_agent.agent_name}){Colors.RESET}")
            else:
                self.log("Game ended in a draw")
        else:
            self.log(f"Game ended: {result}")

    def handle_move(self, move, player_num, is_random=False):
        if not isinstance(move, str):
            self.log(f"Invalid move format by Player {player_num}: move must be a string")
            return "forfeit"
        
        move_parts = move.upper().split(':')
        direction_str = move_parts[0]
        use_boost = len(move_parts) > 1 and move_parts[1] == 'BOOST'
        
        direction_map = {
            'UP': Direction.UP,
            'DOWN': Direction.DOWN,
            'LEFT': Direction.LEFT,
            'RIGHT': Direction.RIGHT,
        }
        
        if direction_str not in direction_map:
            self.log(f"Invalid direction by Player {player_num}: {direction_str}")
            return "forfeit"
        
        direction = direction_map[direction_str]
        
        agent = self.game.agent1 if player_num == 1 else self.game.agent2
        current_dir = agent.direction
        
        cur_dx, cur_dy = current_dir.value
        req_dx, req_dy = direction.value
        if (req_dx, req_dy) == (-cur_dx, -cur_dy):
            self.log(f"Player {player_num} attempted invalid move (opposite direction). Using current direction instead.")
            direction = current_dir
            direction_str = {Direction.UP: 'UP', Direction.DOWN: 'DOWN', 
                           Direction.LEFT: 'LEFT', Direction.RIGHT: 'RIGHT'}[direction]
        
        self.log(f"Player {player_num}'s move: {direction_str}{' (BOOST)' if use_boost else ''}{' (RANDOM)' if is_random else ''}")
        
        move_abbrev = {'UP': 'U', 'DOWN': 'D', 'LEFT': 'L', 'RIGHT': 'R'}
        boost_marker = 'B' if use_boost else ''
        random_marker = 'R' if is_random else ''
        self.game_str += f"{player_num}{move_abbrev[direction_str]}{boost_marker}{random_marker}-"
        
        return (True, use_boost, direction)

async def get_player_move(judge, player_num, random_moves_left):
    move = None
    validation = None
    
    for attempt in range(1, 3):
        move = await judge.get_move(player_num, attempt, random_moves_left)
        if move:
            validation = judge.handle_move(move, player_num, is_random=False)
            if validation == "forfeit":
                return ("forfeit", False, False)
            elif validation:
                boost = validation[1]
                direction = validation[2]
                return (direction, boost, False)
        judge.log(f"  Player {player_num} Attempt {attempt} failed")
    
    if not move or not validation:
        if random_moves_left > 0:
            judge.log(f"Using random move for Player {player_num} ({random_moves_left} random moves left)")
            random_agent = RandomPlayer(player_num)
            direction = random_agent.get_best_move()
            dir_to_str = {Direction.UP: 'UP', Direction.DOWN: 'DOWN', Direction.LEFT: 'LEFT', Direction.RIGHT: 'RIGHT'}
            validation = judge.handle_move(dir_to_str[direction], player_num, is_random=True)
            return (direction, False, True)
        else:
            judge.log(f"Player {player_num} has no random moves left. Forfeiting.")
            return ("forfeit", False, False)
    
    return ("forfeit", False, False)

async def main():
    parser = argparse.ArgumentParser(description='Tournament Judge Engine')
    parser.add_argument('--game-id', type=str, help='Unique game identifier')
    parser.add_argument('--p1-url', type=str, default='http://localhost:5008', help='Player 1 URL')
    parser.add_argument('--p2-url', type=str, default='http://localhost:5009', help='Player 2 URL')
    parser.add_argument('--tournament-mode', action='store_true', help='Enable tournament mode (JSON output)')
    parser.add_argument('--silent', action='store_true', help='Suppress console output')
    
    args = parser.parse_args()
    
    judge = Judge(
        args.p1_url, 
        args.p2_url, 
        game_id=args.game_id,
        tournament_mode=args.tournament_mode,
        silent=args.silent
    )
    
    if not args.silent:
        print("Judge engine starting up, waiting for agents...")
    
    # Reduced wait time in tournament mode
    if args.tournament_mode:
        time.sleep(1)  # Just 1 second in tournament mode
    else:
        time.sleep(5)  # Full 5 seconds in standalone mode

    PLAYER1_URL = args.p1_url
    PLAYER2_URL = args.p2_url

    judge.log(f"Creating judge for {PLAYER1_URL} and {PLAYER2_URL}...")
    
    await judge.create_session()

    try:
        if not await judge.check_latency():
            judge.log("Failed to connect to one or both players")
            return
            
        judge.log(f"{Colors.RED}Player 1{Colors.RESET}: {judge.p1_agent.agent_name} ({judge.p1_agent.participant})")
        judge.log(f"{Colors.BLUE}Player 2{Colors.RESET}: {judge.p2_agent.agent_name} ({judge.p2_agent.participant})")
        judge.log(f"Initial latencies - P1: {judge.p1_agent.latency:.3f}s, P2: {judge.p2_agent.latency:.3f}s")
        
        judge.log("Sending initial game state...")
        if not await judge.send_state_both():
            judge.log("Failed to send initial state")
            return

        p1_random = 5
        p2_random = 5

        while True:
            judge.log(f"\n=== Turn {judge.game.turns + 1} ===")
            
            judge.log("Requesting moves from both players...")
            p1_task = get_player_move(judge, 1, p1_random)
            p2_task = get_player_move(judge, 2, p2_random)
            
            results = await asyncio.gather(p1_task, p2_task)
            
            p1_direction, p1_boost, p1_used_random = results[0]
            p2_direction, p2_boost, p2_used_random = results[1]
            
            if p1_direction == "forfeit":
                judge.log("Player 1 forfeited")
                await judge.end_game(GameResult.AGENT2_WIN)
                judge.log("Game String:", judge.game_str)
                return
            
            if p2_direction == "forfeit":
                judge.log("Player 2 forfeited")
                await judge.end_game(GameResult.AGENT1_WIN)
                judge.log("Game String:", judge.game_str)
                return
            
            if p1_used_random:
                p1_random -= 1
            if p2_used_random:
                p2_random -= 1
            
            result = judge.game.step(p1_direction, p2_direction, p1_boost, p2_boost)
            
            await judge.send_state_both()
            
            # Emit turn state for tournament
            judge.emit_turn_state()
            
            judge.display_colored_board()
            judge.log(f"{Colors.RED}Agent 1{Colors.RESET}: Trail Length={judge.game.agent1.length}, Alive={judge.game.agent1.alive}, Boosts={judge.game.agent1.boosts_remaining}")
            judge.log(f"{Colors.BLUE}Agent 2{Colors.RESET}: Trail Length={judge.game.agent2.length}, Alive={judge.game.agent2.alive}, Boosts={judge.game.agent2.boosts_remaining}")
            
            if result is not None:
                await judge.end_game(result)
                judge.log("Game String:", judge.game_str)
                break
            
            if judge.game.turns >= 500:
                judge.log("Maximum turns reached")
                await judge.end_game(GameResult.DRAW)
                judge.log("Game String:", judge.game_str)
                break
    
    finally:
        await judge.close_session()


if __name__ == "__main__":
    asyncio.run(main())
    sys.exit(0)

