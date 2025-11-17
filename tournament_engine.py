import asyncio
import subprocess
import sys
import json
import time
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from case_closed_game import GameResult
from agent_manager import AgentManager, AgentInfo


class GameRunner:
    """Manages spawning and monitoring of judge processes."""
    
    def __init__(self, python_exe: str, project_root: str):
        self.python_exe = python_exe
        self.project_root = project_root
    
    async def run_game(self, game_id: str, agent1: AgentInfo, agent2: AgentInfo, 
                       socketio=None) -> Tuple[str, str, str, int, int]:
        """
        Run a single game and return the result.
        Returns: (game_id, winner, agent1_id, agent2_id, agent1_length, agent2_length)
        """
        cmd = [
            self.python_exe,
            "tournament_judge.py",
            "--game-id", game_id,
            "--p1-url", agent1.url,
            "--p2-url", agent2.url,
            "--tournament-mode",
            "--silent"
        ]
        
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.project_root
            )
            
            # NOW emit game_started (game is actually running)
            if socketio:
                socketio.emit('game_started', {
                    'game_id': game_id,
                    'agent1': {'id': agent1.agent_id, 'name': agent1.agent_name},
                    'agent2': {'id': agent2.agent_id, 'name': agent2.agent_name}
                })
            
            winner = None
            agent1_length = 0
            agent2_length = 0
            turns = 0
            
            # Read JSON output line by line
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                
                try:
                    data = json.loads(line.decode().strip())
                    
                    if data.get("type") == "turn":
                        # Broadcast turn update via socketio
                        if socketio:
                            turn_num = data.get('turn')
                            # Only emit every 3rd turn to reduce WebSocket traffic
                            if turn_num % 3 == 0:
                                socketio.emit('game_update', {
                                    'game_id': game_id,
                                    'turn': turn_num,
                                    'board': data.get('board'),
                                    'agent1': data.get('agent1'),
                                    'agent2': data.get('agent2')
                                })
                                if turn_num % 10 == 0:
                                    print(f"  📡 Turn {turn_num} update for {game_id}")
                    
                    elif data.get("type") == "result":
                        winner = data.get("winner")
                        turns = data.get("turns", 0)
                        agent1_length = data.get("agent1_length", 0)
                        agent2_length = data.get("agent2_length", 0)
                        
                        # Broadcast game completion
                        if socketio:
                            print(f"  📡 Game complete: {game_id} - Winner: {winner}")
                            socketio.emit('game_complete', {
                                'game_id': game_id,
                                'winner': winner,
                                'agent1_name': agent1.agent_name,
                                'agent2_name': agent2.agent_name,
                                'turns': turns
                            })
                
                except json.JSONDecodeError:
                    pass  # Ignore non-JSON lines
            
            await process.wait()
            
            return (game_id, winner, agent1.agent_id, agent2.agent_id, agent1_length, agent2_length)
            
        except Exception as e:
            print(f"Error running game {game_id}: {e}")
            return (game_id, "ERROR", agent1.agent_id, agent2.agent_id, 0, 0)


class ScoreTracker:
    """Tracks wins, losses, and standings for agents."""
    
    def __init__(self):
        self.scores: Dict[str, Dict] = defaultdict(lambda: {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "points": 0.0,
            "total_trail_length": 0,
            "games_played": 0
        })
    
    def record_game(self, agent1_id: str, agent2_id: str, winner: str, 
                   agent1_length: int, agent2_length: int):
        """Record the result of a game."""
        self.scores[agent1_id]["games_played"] += 1
        self.scores[agent2_id]["games_played"] += 1
        
        self.scores[agent1_id]["total_trail_length"] += agent1_length
        self.scores[agent2_id]["total_trail_length"] += agent2_length
        
        if winner == "AGENT1_WIN":
            self.scores[agent1_id]["wins"] += 1
            self.scores[agent1_id]["points"] += 1.0
            self.scores[agent2_id]["losses"] += 1
        elif winner == "AGENT2_WIN":
            self.scores[agent2_id]["wins"] += 1
            self.scores[agent2_id]["points"] += 1.0
            self.scores[agent1_id]["losses"] += 1
        elif winner == "DRAW":
            self.scores[agent1_id]["draws"] += 1
            self.scores[agent2_id]["draws"] += 1
            self.scores[agent1_id]["points"] += 0.5
            self.scores[agent2_id]["points"] += 0.5
    
    def get_standings(self, agent_ids: List[str]) -> List[Tuple[str, Dict]]:
        """Get sorted standings for a list of agents."""
        standings = [(aid, self.scores[aid]) for aid in agent_ids]
        # Sort by points (desc), then wins (desc), then trail length (desc)
        standings.sort(key=lambda x: (
            -x[1]["points"],
            -x[1]["wins"],
            -x[1]["total_trail_length"]
        ))
        return standings
    
    def get_top_n(self, agent_ids: List[str], n: int) -> List[str]:
        """Get top N agents by standings."""
        standings = self.get_standings(agent_ids)
        return [agent_id for agent_id, _ in standings[:n]]
    
    def get_leaderboard_dict(self, agent_ids: List[str]) -> List[Dict]:
        """Get leaderboard as list of dicts for JSON serialization."""
        standings = self.get_standings(agent_ids)
        leaderboard = []
        for rank, (agent_id, stats) in enumerate(standings, 1):
            leaderboard.append({
                "rank": rank,
                "agent_id": agent_id,
                "wins": stats["wins"],
                "losses": stats["losses"],
                "draws": stats["draws"],
                "points": stats["points"],
                "win_rate": stats["wins"] / stats["games_played"] if stats["games_played"] > 0 else 0.0
            })
        return leaderboard


class BracketManager:
    """Manages a single bracket's round-robin tournament."""
    
    def __init__(self, bracket_name: str, agents: List[AgentInfo], 
                 game_runner: GameRunner, score_tracker: ScoreTracker):
        self.bracket_name = bracket_name
        self.agents = agents
        self.agent_ids = [a.agent_id for a in agents]
        self.game_runner = game_runner
        self.score_tracker = score_tracker
        self.matchups = self.generate_round_robin()
    
    def generate_round_robin(self) -> List[Tuple[AgentInfo, AgentInfo]]:
        """Generate all matchups for round-robin."""
        matchups = []
        for i in range(len(self.agents)):
            for j in range(i + 1, len(self.agents)):
                matchups.append((self.agents[i], self.agents[j]))
        return matchups
    
    async def run_bracket(self, max_concurrent: int = 6, socketio=None) -> List[str]:
        """
        Run all games in the bracket with concurrency limit.
        Returns list of top finalists.
        """
        print(f"\n{'='*60}")
        print(f"Starting {self.bracket_name}")
        print(f"  Agents: {len(self.agents)}")
        print(f"  Total games: {len(self.matchups)}")
        print(f"  Max concurrent: {max_concurrent}")
        print(f"{'='*60}\n")
        
        if socketio:
            socketio.emit('phase_started', {
                'phase': self.bracket_name.lower().replace(' ', '_'),
                'bracket_name': self.bracket_name,
                'total_games': len(self.matchups)
            })
        
        # Run games in batches
        completed_games = 0
        for i in range(0, len(self.matchups), max_concurrent):
            batch = self.matchups[i:i + max_concurrent]
            batch_num = (i // max_concurrent) + 1
            total_batches = (len(self.matchups) + max_concurrent - 1) // max_concurrent
            
            print(f"\n[{self.bracket_name}] Batch {batch_num}/{total_batches} ({len(batch)} games)")
            
            # Run batch concurrently (game_started events now emitted when games actually spawn)
            tasks = []
            for agent1, agent2 in batch:
                game_id = f"{self.bracket_name.lower().replace(' ', '_')}_{agent1.agent_id}_vs_{agent2.agent_id}"
                tasks.append(self.game_runner.run_game(game_id, agent1, agent2, socketio))
            
            results = await asyncio.gather(*tasks)
            
            # Record results
            for game_id, winner, agent1_id, agent2_id, agent1_length, agent2_length in results:
                self.score_tracker.record_game(agent1_id, agent2_id, winner, agent1_length, agent2_length)
                print(f"  ✓ {agent1_id} vs {agent2_id}: {winner}")
                completed_games += 1
            
            # Emit leaderboard update
            if socketio:
                leaderboard = self.score_tracker.get_leaderboard_dict(self.agent_ids)
                socketio.emit('leaderboard_update', {
                    'bracket': self.bracket_name,
                    'leaderboard': leaderboard,
                    'games_completed': completed_games,
                    'total_games': len(self.matchups)
                })
            
            await asyncio.sleep(1)  # Brief pause between batches
        
        # Get final standings
        standings = self.score_tracker.get_standings(self.agent_ids)
        
        print(f"\n{self.bracket_name} - Final Standings:")
        print(f"{'Rank':<6} {'Agent':<30} {'W':<4} {'L':<4} {'D':<4} {'Points':<8}")
        print("-" * 60)
        for rank, (agent_id, stats) in enumerate(standings, 1):
            print(f"{rank:<6} {agent_id:<30} {stats['wins']:<4} {stats['losses']:<4} "
                  f"{stats['draws']:<4} {stats['points']:<8.1f}")
        
        if socketio:
            socketio.emit('bracket_complete', {
                'bracket': self.bracket_name,
                'standings': self.score_tracker.get_leaderboard_dict(self.agent_ids)
            })
        
        return standings


class FinalsManager:
    """Manages the finals round."""
    
    def __init__(self, finalists: List[AgentInfo], game_runner: GameRunner, 
                 score_tracker: ScoreTracker):
        self.finalists = finalists
        self.finalist_ids = [f.agent_id for f in finalists]
        self.game_runner = game_runner
        self.score_tracker = score_tracker
        self.matchups = self.generate_round_robin()
    
    def generate_round_robin(self) -> List[Tuple[AgentInfo, AgentInfo]]:
        """Generate all matchups for finals round-robin."""
        matchups = []
        for i in range(len(self.finalists)):
            for j in range(i + 1, len(self.finalists)):
                matchups.append((self.finalists[i], self.finalists[j]))
        return matchups
    
    async def run_finals(self, max_concurrent: int = 6, socketio=None):
        """Run finals round."""
        print(f"\n{'='*60}")
        print(f"Starting FINALS")
        print(f"  Finalists: {len(self.finalists)}")
        print(f"  Total games: {len(self.matchups)}")
        print(f"{'='*60}\n")
        
        if socketio:
            socketio.emit('phase_started', {
                'phase': 'finals',
                'bracket_name': 'Finals',
                'total_games': len(self.matchups)
            })
        
        # Run games in batches
        completed_games = 0
        for i in range(0, len(self.matchups), max_concurrent):
            batch = self.matchups[i:i + max_concurrent]
            batch_num = (i // max_concurrent) + 1
            total_batches = (len(self.matchups) + max_concurrent - 1) // max_concurrent
            
            print(f"\n[FINALS] Batch {batch_num}/{total_batches} ({len(batch)} games)")
            
            # Run batch concurrently (game_started events now emitted when games actually spawn)
            tasks = []
            for agent1, agent2 in batch:
                game_id = f"finals_{agent1.agent_id}_vs_{agent2.agent_id}"
                tasks.append(self.game_runner.run_game(game_id, agent1, agent2, socketio))
            
            results = await asyncio.gather(*tasks)
            
            for game_id, winner, agent1_id, agent2_id, agent1_length, agent2_length in results:
                self.score_tracker.record_game(agent1_id, agent2_id, winner, agent1_length, agent2_length)
                print(f"  ✓ {agent1_id} vs {agent2_id}: {winner}")
                completed_games += 1
            
            if socketio:
                leaderboard = self.score_tracker.get_leaderboard_dict(self.finalist_ids)
                socketio.emit('leaderboard_update', {
                    'bracket': 'Finals',
                    'leaderboard': leaderboard,
                    'games_completed': completed_games,
                    'total_games': len(self.matchups)
                })
            
            await asyncio.sleep(1)
        
        # Get final standings
        standings = self.score_tracker.get_standings(self.finalist_ids)
        
        print(f"\nFINALS - Final Standings:")
        print(f"{'Rank':<6} {'Agent':<30} {'W':<4} {'L':<4} {'D':<4} {'Points':<8}")
        print("-" * 60)
        for rank, (agent_id, stats) in enumerate(standings, 1):
            print(f"{rank:<6} {agent_id:<30} {stats['wins']:<4} {stats['losses']:<4} "
                  f"{stats['draws']:<4} {stats['points']:<8.1f}")
        
        return standings


class TournamentEngine:
    """Main tournament orchestrator."""
    
    def __init__(self, agent_manager: AgentManager, socketio=None):
        self.agent_manager = agent_manager
        self.socketio = socketio
        self.score_tracker = ScoreTracker()
        self.game_runner = GameRunner(sys.executable, agent_manager.project_root)
        self.max_concurrent_games = agent_manager.config['tournament']['max_concurrent_games']
        self.finalists_per_bracket = agent_manager.config['brackets']['finalists_per_bracket']
    
    async def run_tournament(self):
        """Run the full tournament."""
        start_time = time.time()
        
        print("\n" + "="*60)
        print("TOURNAMENT STARTING")
        print("="*60)
        
        if self.socketio:
            self.socketio.emit('tournament_started', {
                'total_agents': len(self.agent_manager.all_agents),
                'bracket_a_size': len(self.agent_manager.bracket_a_agents),
                'bracket_b_size': len(self.agent_manager.bracket_b_agents)
            })
        
        # Phase 1: Bracket A
        print("\n### PHASE 1: BRACKET A ###")
        bracket_a_healthy = await self.agent_manager.start_bracket(self.agent_manager.bracket_a_agents)
        
        if len(bracket_a_healthy) < 2:
            print(f"ERROR: Not enough healthy agents in Bracket A ({len(bracket_a_healthy)}/2 minimum)")
            print(f"Healthy: {[a.agent_id for a in bracket_a_healthy]}")
            print("Tournament cannot continue. Please check agent health.")
            return []
        
        bracket_a_manager = BracketManager(
            "Bracket A", bracket_a_healthy, self.game_runner, self.score_tracker
        )
        await bracket_a_manager.run_bracket(self.max_concurrent_games, self.socketio)
        
        # Get Bracket A finalists
        bracket_a_finalist_ids = self.score_tracker.get_top_n(
            [a.agent_id for a in bracket_a_healthy],
            self.finalists_per_bracket
        )
        
        print(f"\nBracket A Finalists: {', '.join(bracket_a_finalist_ids)}")
        
        # Shutdown Bracket A agents
        self.agent_manager.shutdown_bracket(bracket_a_healthy)
        await asyncio.sleep(2)
        
        # Phase 2: Bracket B
        print("\n### PHASE 2: BRACKET B ###")
        bracket_b_healthy = await self.agent_manager.start_bracket(self.agent_manager.bracket_b_agents)
        
        if len(bracket_b_healthy) < 2:
            print(f"ERROR: Not enough healthy agents in Bracket B ({len(bracket_b_healthy)}/2 minimum)")
            print(f"Healthy: {[a.agent_id for a in bracket_b_healthy]}")
            print("Tournament cannot continue. Please check agent health.")
            return []
        
        bracket_b_manager = BracketManager(
            "Bracket B", bracket_b_healthy, self.game_runner, self.score_tracker
        )
        await bracket_b_manager.run_bracket(self.max_concurrent_games, self.socketio)
        
        # Get Bracket B finalists
        bracket_b_finalist_ids = self.score_tracker.get_top_n(
            [a.agent_id for a in bracket_b_healthy],
            self.finalists_per_bracket
        )
        
        print(f"\nBracket B Finalists: {', '.join(bracket_b_finalist_ids)}")
        
        # Shutdown Bracket B agents
        self.agent_manager.shutdown_bracket(bracket_b_healthy)
        await asyncio.sleep(2)
        
        # Phase 3: Finals
        print("\n### PHASE 3: FINALS ###")
        all_finalist_ids = bracket_a_finalist_ids + bracket_b_finalist_ids
        finalists = self.agent_manager.get_agents_by_ids(all_finalist_ids)
        
        # Reassign ports for finalists (5008-5019)
        for idx, finalist in enumerate(finalists):
            finalist.port = 5008 + idx
            finalist.url = f"http://localhost:{finalist.port}"
        
        finals_healthy = await self.agent_manager.start_bracket(finalists)
        
        if len(finals_healthy) < 2:
            print(f"ERROR: Not enough healthy finalists ({len(finals_healthy)}/2 minimum)")
            print(f"Healthy: {[a.agent_id for a in finals_healthy]}")
            print("Cannot run finals. Determining winner from bracket results.")
            # Return podium from bracket winners only
            return self.score_tracker.get_leaderboard_dict(all_finalist_ids)[:3]
        
        finals_manager = FinalsManager(finals_healthy, self.game_runner, self.score_tracker)
        await finals_manager.run_finals(self.max_concurrent_games, self.socketio)
        
        # Get overall standings
        overall_standings = self.score_tracker.get_standings(all_finalist_ids)
        
        print("\n" + "="*60)
        print("TOURNAMENT COMPLETE - FINAL PODIUM")
        print("="*60)
        print(f"\n{'Place':<8} {'Agent':<30} {'Total W':<8} {'Total L':<8} {'Total Points':<12}")
        print("-" * 70)
        
        podium = []
        for rank, (agent_id, stats) in enumerate(overall_standings[:3], 1):
            print(f"{'🥇' if rank == 1 else '🥈' if rank == 2 else '🥉'} {rank:<5} "
                  f"{agent_id:<30} {stats['wins']:<8} {stats['losses']:<8} {stats['points']:<12.1f}")
            podium.append({
                'rank': rank,
                'agent_id': agent_id,
                'wins': stats['wins'],
                'losses': stats['losses'],
                'points': stats['points']
            })
        
        # Shutdown all finalists
        self.agent_manager.shutdown_bracket(finals_healthy)
        
        elapsed_time = time.time() - start_time
        print(f"\nTotal tournament time: {elapsed_time/60:.1f} minutes")
        
        if self.socketio:
            self.socketio.emit('tournament_complete', {
                'podium': podium,
                'all_standings': self.score_tracker.get_leaderboard_dict(all_finalist_ids),
                'duration_seconds': elapsed_time
            })
        
        return podium


# Test function
async def test_tournament():
    """Test tournament with limited agents."""
    manager = AgentManager()
    
    # Discover agents
    manager.discover_agents()
    manager.split_into_brackets()
    
    # Run tournament
    engine = TournamentEngine(manager)
    await engine.run_tournament()


if __name__ == "__main__":
    asyncio.run(test_tournament())

