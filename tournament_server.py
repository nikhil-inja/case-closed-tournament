from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit, join_room, leave_room
from flask_cors import CORS
import threading
import asyncio
import uuid
from agent_manager import AgentManager
from tournament_engine import TournamentEngine

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=True, engineio_logger=False)

# Global state
tournament_state = {
    "status": "idle",  # idle, running, complete
    "tournament_id": None,
    "phase": None,  # bracket_a, bracket_b, finals, complete
    "active_games": [],
    "leaderboard": [],
    "current_round": None,
    "podium": None
}

agent_manager = None
tournament_engine = None
tournament_thread = None


class SocketIOWrapper:
    """Wrapper to ensure socketio emissions work from background threads."""
    def __init__(self, socketio_instance):
        self.socketio = socketio_instance
    
    def emit(self, event, data):
        """Emit event from background thread safely."""
        global tournament_state
        try:
            with app.app_context():
                self.socketio.emit(event, data, namespace='/')
                
                # Update tournament_state based on events
                if event == 'game_started':
                    if 'active_games' in tournament_state:
                        # Check if game already exists
                        game_exists = any(g.get('game_id') == data.get('game_id') for g in tournament_state['active_games'])
                        if not game_exists:
                            tournament_state['active_games'].append(data)
                
                elif event == 'game_complete':
                    if 'active_games' in tournament_state:
                        tournament_state['active_games'] = [
                            g for g in tournament_state['active_games'] 
                            if g.get('game_id') != data.get('game_id')
                        ]
                
                elif event == 'leaderboard_update':
                    tournament_state['leaderboard'] = data.get('leaderboard', [])
                
                elif event == 'phase_started':
                    tournament_state['phase'] = data.get('phase')
                    tournament_state['current_round'] = data.get('bracket_name')
                    tournament_state['active_games'] = []  # Clear on new phase
                    
        except Exception as e:
            print(f"Error emitting {event}: {e}")


def run_tournament_async():
    """Run tournament in async context within thread."""
    global tournament_state
    
    try:
        # Create new event loop for this thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        # Wrap socketio for thread-safe emissions
        socketio_wrapper = SocketIOWrapper(socketio)
        tournament_engine.socketio = socketio_wrapper
        
        # Run tournament
        podium = loop.run_until_complete(tournament_engine.run_tournament())
        
        # Check if tournament completed successfully
        if podium and len(podium) > 0:
            # Update state
            tournament_state["status"] = "complete"
            tournament_state["phase"] = "complete"
            tournament_state["podium"] = podium
            
            # Emit completion
            socketio_wrapper.emit('tournament_complete', {
                'podium': podium
            })
            print("\n✅ Tournament completed successfully!")
        else:
            # Tournament failed or was cancelled
            print("\n❌ Tournament did not complete - insufficient healthy agents")
            tournament_state["status"] = "error"
            tournament_state["phase"] = "error"
            socketio_wrapper.emit('tournament_error', {
                'error': 'Tournament failed - not enough healthy agents to continue'
            })
        
    except Exception as e:
        print(f"Tournament error: {e}")
        import traceback
        traceback.print_exc()
        tournament_state["status"] = "error"
        socketio.emit('tournament_error', {'error': str(e)})
    finally:
        # Cleanup
        if agent_manager:
            agent_manager.shutdown_all()


@app.route('/')
def index():
    return jsonify({
        "service": "Tournament Server",
        "status": "running",
        "version": "1.0"
    })


@app.route('/api/tournament/start', methods=['POST'])
def start_tournament():
    """Start a new tournament."""
    global tournament_state, agent_manager, tournament_engine, tournament_thread
    
    if tournament_state["status"] == "running":
        return jsonify({"error": "Tournament already running"}), 400
    
    try:
        # Initialize agent manager
        agent_manager = AgentManager()
        agent_manager.discover_agents()
        agent_manager.split_into_brackets()
        
        # Initialize tournament engine with None (will be set in thread)
        tournament_engine = TournamentEngine(agent_manager, None)
        
        # Reset state
        tournament_id = str(uuid.uuid4())
        tournament_state = {
            "status": "running",
            "tournament_id": tournament_id,
            "phase": "bracket_a",
            "active_games": [],
            "leaderboard": [],
            "current_round": "Bracket A Round Robin",
            "podium": None
        }
        
        # Start tournament in background thread
        tournament_thread = threading.Thread(target=run_tournament_async, daemon=True)
        tournament_thread.start()
        
        return jsonify({
            "status": "started",
            "tournament_id": tournament_id,
            "total_agents": len(agent_manager.all_agents)
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/tournament/status', methods=['GET'])
def get_status():
    """Get current tournament status."""
    # Return current state including any active games
    return jsonify(tournament_state)


@app.route('/api/tournament/reset', methods=['POST'])
def reset_tournament():
    """Reset/stop current tournament."""
    global tournament_state, agent_manager
    
    # Shutdown all agents
    if agent_manager:
        agent_manager.shutdown_all()
    
    # Reset state
    tournament_state = {
        "status": "idle",
        "tournament_id": None,
        "phase": None,
        "active_games": [],
        "leaderboard": [],
        "current_round": None,
        "podium": None
    }
    
    socketio.emit('tournament_reset', {})
    
    return jsonify({"status": "reset"})


@app.route('/api/agents', methods=['GET'])
def list_agents():
    """List all discovered agents."""
    if not agent_manager:
        return jsonify({"agents": []})
    
    agents = []
    for agent in agent_manager.all_agents:
        agents.append({
            "agent_id": agent.agent_id,
            "port": agent.port,
            "url": agent.url,
            "healthy": agent.healthy,
            "agent_name": agent.agent_name,
            "participant": agent.participant
        })
    
    return jsonify({"agents": agents})


# WebSocket events

@socketio.on('connect')
def handle_connect():
    print(f'Client connected: {request.sid}')
    emit('connected', {'status': 'connected'})


@socketio.on('disconnect')
def handle_disconnect():
    print(f'Client disconnected: {request.sid}')


@socketio.on('subscribe_game')
def handle_subscribe_game(data):
    """Subscribe to updates for a specific game."""
    game_id = data.get('game_id')
    if game_id:
        join_room(f'game_{game_id}')
        print(f'Client {request.sid} subscribed to game {game_id}')


@socketio.on('unsubscribe_game')
def handle_unsubscribe_game(data):
    """Unsubscribe from a specific game."""
    game_id = data.get('game_id')
    if game_id:
        leave_room(f'game_{game_id}')
        print(f'Client {request.sid} unsubscribed from game {game_id}')


@socketio.on('get_tournament_status')
def handle_get_status():
    """Client requests current tournament status."""
    emit('tournament_status', tournament_state)


if __name__ == '__main__':
    print("="*60)
    print("Tournament Server Starting")
    print("="*60)
    print(f"Server will run on http://localhost:5000")
    print(f"Frontend should connect to ws://localhost:5000")
    print("="*60)
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)

