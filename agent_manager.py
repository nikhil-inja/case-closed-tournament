import os
import sys
import subprocess
import asyncio
import aiohttp
import time
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Tuple

class AgentInfo:
    """Stores information about a discovered agent."""
    def __init__(self, file_path: str, agent_id: str, port: int):
        self.file_path = file_path
        self.agent_id = agent_id
        self.port = port
        self.url = f"http://localhost:{port}"
        self.process: Optional[subprocess.Popen] = None
        self.participant: Optional[str] = None
        self.agent_name: Optional[str] = None
        self.healthy = False
    
    def __repr__(self):
        return f"AgentInfo({self.agent_id}, port={self.port}, healthy={self.healthy})"

class AgentManager:
    """Manages discovery, startup, health checking, and shutdown of tournament agents."""
    
    def __init__(self, config_path: str = "tournament_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.base_port = self.config['tournament']['base_port']
        self.health_check_timeout = self.config['agent_startup']['health_check_timeout']
        self.health_check_interval = self.config['agent_startup']['health_check_interval']
        
        self.all_agents: List[AgentInfo] = []
        self.bracket_a_agents: List[AgentInfo] = []
        self.bracket_b_agents: List[AgentInfo] = []
        
        # Get project root for PYTHONPATH
        self.project_root = os.path.dirname(os.path.abspath(__file__))
    
    def discover_agents(self) -> List[AgentInfo]:
        """Discover all agent files in the players/ folder."""
        players_dir = Path(self.project_root) / "players"
        
        if not players_dir.exists():
            raise FileNotFoundError(f"Players directory not found: {players_dir}")
        
        # Find all .py files in players/ folder
        agent_files = sorted([f for f in players_dir.glob("*.py") if f.is_file()])
        
        print(f"Discovered {len(agent_files)} agents in {players_dir}")
        
        # Create AgentInfo objects
        agents = []
        for idx, file_path in enumerate(agent_files):
            agent_id = file_path.stem  # filename without extension
            port = self.base_port + idx
            agent_info = AgentInfo(str(file_path), agent_id, port)
            agents.append(agent_info)
            print(f"  [{idx}] {agent_id} -> port {port}")
        
        self.all_agents = agents
        return agents
    
    def split_into_brackets(self):
        """Split discovered agents into Bracket A and Bracket B."""
        bracket_a_size = self.config['brackets']['bracket_a_size']
        bracket_b_size = self.config['brackets']['bracket_b_size']
        
        self.bracket_a_agents = self.all_agents[:bracket_a_size]
        self.bracket_b_agents = self.all_agents[bracket_a_size:bracket_a_size + bracket_b_size]
        
        print(f"\nBracket A: {len(self.bracket_a_agents)} agents (ports {self.bracket_a_agents[0].port}-{self.bracket_a_agents[-1].port})")
        print(f"Bracket B: {len(self.bracket_b_agents)} agents (ports {self.bracket_b_agents[0].port}-{self.bracket_b_agents[-1].port})")
    
    def start_agent(self, agent: AgentInfo) -> bool:
        """Start a single agent as a subprocess."""
        try:
            # Set up environment with PYTHONPATH and PORT
            env = os.environ.copy()
            env['PYTHONPATH'] = self.project_root
            env['PORT'] = str(agent.port)  # Pass port as environment variable
            env['FLASK_RUN_PORT'] = str(agent.port)  # Alternative env var some agents might use
            
            # Get Python executable from current environment
            python_exe = sys.executable
            
            # Start agent process
            process = subprocess.Popen(
                [python_exe, agent.file_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=self.project_root,
                text=True
            )
            
            agent.process = process
            print(f"  ▶️  Started {agent.agent_id} (PID: {process.pid}) targeting port {agent.port}")
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to start {agent.agent_id}: {e}")
            return False
    
    async def check_agent_health(self, agent: AgentInfo) -> bool:
        """Check if agent is responding to HTTP requests."""
        start_time = time.time()
        
        async with aiohttp.ClientSession() as session:
            while time.time() - start_time < self.health_check_timeout:
                try:
                    async with session.get(agent.url, timeout=aiohttp.ClientTimeout(total=1)) as response:
                        if response.status == 200:
                            data = await response.json()
                            agent.participant = data.get('participant', 'Unknown')
                            agent.agent_name = data.get('agent_name', agent.agent_id)
                            agent.healthy = True
                            print(f"  ✓ {agent.agent_id} is healthy: {agent.agent_name} ({agent.participant})")
                            return True
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                
                await asyncio.sleep(self.health_check_interval)
        
        print(f"  ✗ {agent.agent_id} failed health check")
        agent.healthy = False
        return False
    
    async def start_bracket(self, bracket_agents: List[AgentInfo]) -> List[AgentInfo]:
        """Start all agents in a bracket and wait for them to be healthy."""
        print(f"\nStarting {len(bracket_agents)} agents...")
        
        # Start all agents
        for agent in bracket_agents:
            self.start_agent(agent)
        
        # Give agents a moment to initialize
        await asyncio.sleep(2)
        
        # Check health of all agents concurrently
        print("Checking agent health...")
        health_checks = [self.check_agent_health(agent) for agent in bracket_agents]
        results = await asyncio.gather(*health_checks)
        
        # Return only healthy agents
        healthy_agents = [agent for agent in bracket_agents if agent.healthy]
        failed_agents = [agent for agent in bracket_agents if not agent.healthy]
        
        if failed_agents:
            print(f"\nWarning: {len(failed_agents)} agents failed to start:")
            for agent in failed_agents:
                print(f"  - {agent.agent_id}")
                if agent.process:
                    agent.process.terminate()
        
        print(f"\n{len(healthy_agents)}/{len(bracket_agents)} agents ready")
        return healthy_agents
    
    def shutdown_agent(self, agent: AgentInfo):
        """Shutdown a single agent gracefully."""
        if agent.process:
            try:
                agent.process.terminate()
                agent.process.wait(timeout=5)
                print(f"Stopped {agent.agent_id}")
            except subprocess.TimeoutExpired:
                agent.process.kill()
                agent.process.wait()
                print(f"Force killed {agent.agent_id}")
            except Exception as e:
                print(f"Error stopping {agent.agent_id}: {e}")
    
    def shutdown_bracket(self, bracket_agents: List[AgentInfo]):
        """Shutdown all agents in a bracket."""
        print(f"\nShutting down {len(bracket_agents)} agents...")
        for agent in bracket_agents:
            self.shutdown_agent(agent)
        print("All agents stopped")
    
    def shutdown_all(self):
        """Shutdown all running agents."""
        all_running = [agent for agent in self.all_agents if agent.process]
        if all_running:
            self.shutdown_bracket(all_running)
    
    def get_agent_by_id(self, agent_id: str) -> Optional[AgentInfo]:
        """Get agent info by agent ID."""
        for agent in self.all_agents:
            if agent.agent_id == agent_id:
                return agent
        return None
    
    def get_agents_by_ids(self, agent_ids: List[str]) -> List[AgentInfo]:
        """Get multiple agents by their IDs."""
        return [self.get_agent_by_id(aid) for aid in agent_ids if self.get_agent_by_id(aid)]


# Test function
async def test_agent_manager():
    """Test the agent manager with agent discovery and startup."""
    manager = AgentManager()
    
    # Discover all agents
    agents = manager.discover_agents()
    print(f"\nTotal agents discovered: {len(agents)}")
    
    # Split into brackets
    manager.split_into_brackets()
    
    # Test starting Bracket A (just first 4 for testing)
    test_agents = manager.bracket_a_agents[:4]
    print(f"\n=== Testing with {len(test_agents)} agents ===")
    
    healthy = await manager.start_bracket(test_agents)
    print(f"\nHealthy agents: {len(healthy)}")
    
    # Wait a bit
    print("\nWaiting 5 seconds...")
    await asyncio.sleep(5)
    
    # Shutdown
    manager.shutdown_bracket(test_agents)


if __name__ == "__main__":
    # Run test
    asyncio.run(test_agent_manager())

