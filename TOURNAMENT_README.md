# Tournament Engine System

A full-stack tournament orchestration system for running round-robin Tron tournaments with live visualization.

## Architecture

- **Backend**: Python (Flask-SocketIO) with agent management and concurrent game execution
- **Frontend**: React with real-time WebSocket updates
- **35 Agents**: Two-bracket system (18 + 17) with 12 finalists

## Tournament Structure

### Round 1 - Two Brackets
- **Bracket A**: 18 agents, 153 games (round-robin)
- **Bracket B**: 17 agents, 136 games (round-robin)
- Top 6 from each bracket advance to finals

### Finals Round
- 12 finalists play round-robin (66 games)
- Combined scoring: Round 1 + Finals
- Top 3 agents = podium placements

## Prerequisites

- Python 3.12 with venv
- Node.js 18+
- All 35 agent files in `players/` folder
- Helper modules in `player_utils/` folders

## Installation

### Backend Setup

```bash
# Activate your Python virtual environment
.\venv\Scripts\Activate

# Install tournament dependencies
pip install -r requirements_tournament.txt
```

### Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install Node dependencies
npm install

# Return to project root
cd ..
```

## Running the Tournament

### Step 1: Start the Backend Server

In your first terminal:

```bash
# Make sure venv is activated
.\venv\Scripts\Activate

# Start tournament server
python tournament_server.py
```

The backend will start on `http://localhost:5000`

### Step 2: Start the Frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

The frontend will start on `http://localhost:5173`

### Step 3: Launch the Tournament

1. Open your browser to `http://localhost:5173`
2. Click the **"Start Tournament"** button
3. Watch games in real-time!

## Features

### Dashboard
- Live phase indicator (Bracket A, Bracket B, Finals)
- Active games grid (clickable to watch live)
- Real-time leaderboard with win/loss/points
- Progress tracking (games completed / total)

### Game View
- Colored board visualization
  - Red 'H' for Agent 1 head
  - Blue 'H' for Agent 2 head
  - Trail markers
- Agent info panels showing:
  - Name & participant
  - Trail length
  - Boosts remaining
  - Alive/Dead status
- Turn counter
- Winner banner

### Podium
- 1st, 2nd, 3rd place display
- Combined statistics
- "Run Tournament Again" button

## Configuration

Edit `tournament_config.yaml` to customize:

```yaml
tournament:
  base_port: 5008
  max_concurrent_games: 6  # Games running simultaneously
  game_timeout: 4          # Seconds per move
  max_turns: 200

brackets:
  bracket_a_size: 18
  bracket_b_size: 17
  finalists_per_bracket: 6

agent_startup:
  health_check_timeout: 15
  health_check_interval: 0.5
```

## Testing with Fewer Agents

To test with 8 agents (4 per bracket):

1. Edit `tournament_config.yaml`:
   ```yaml
   brackets:
     bracket_a_size: 4
     bracket_b_size: 4
     finalists_per_bracket: 2
   ```

2. Create a `players_test/` folder with 8 test agents
3. Temporarily modify `agent_manager.py` to use `players_test/` instead of `players/`

## Port Allocation

- **Tournament Server**: 5000
- **Frontend Dev Server**: 5173
- **Bracket A Agents**: 5008-5025 (18 ports)
- **Bracket B Agents**: 5026-5042 (17 ports)
- **Finals Agents**: 5008-5019 (reassigned)

## Troubleshooting

### Backend won't start
- Ensure venv is activated
- Install dependencies: `pip install -r requirements_tournament.txt`
- Check if port 5000 is available

### Frontend won't start
- Navigate to `frontend/` directory
- Run `npm install` again
- Check if port 5173 is available

### Agents fail health check
- Verify all agent files are in `players/` folder
- Check `player_utils/` folders have required dependencies
- Look at terminal for specific agent error messages

### WebSocket connection failed
- Ensure backend is running first
- Check browser console for connection errors
- Verify CORS is not blocking (should be configured)

### Games not starting
- Check that agents respond to health checks
- Look for Python errors in tournament server terminal
- Verify agents have proper Flask endpoints (`/`, `/send-state`, `/send-move`, `/end`)

## Performance Notes

- **Estimated Duration**: 30-40 minutes for full 35-agent tournament
- **Concurrent Games**: Default 6 (configurable)
- **Resource Usage**: ~18 Python processes max at any time
- **Memory**: ~2-3 GB total

## File Structure

```
case-closed-starter-code/
├── tournament_config.yaml       # Configuration
├── agent_manager.py             # Agent discovery & lifecycle
├── tournament_engine.py         # Core tournament logic
├── tournament_judge.py          # Modified judge with JSON output
├── tournament_server.py         # Flask-SocketIO server
├── requirements_tournament.txt  # Backend dependencies
├── players/                     # 35 agent files
├── player_utils/                # Agent helper modules
└── frontend/
    ├── package.json
    ├── vite.config.js
    ├── public/
    └── src/
        ├── main.jsx
        ├── App.jsx
        ├── components/
        │   ├── Dashboard.jsx
        │   ├── GameView.jsx
        │   ├── PhaseIndicator.jsx
        │   ├── GameCard.jsx
        │   ├── Leaderboard.jsx
        │   └── Podium.jsx
        ├── services/
        │   └── websocket.js
        └── styles/
            └── *.css
```

## API Endpoints

### REST API
- `POST /api/tournament/start` - Start new tournament
- `GET /api/tournament/status` - Get current status
- `POST /api/tournament/reset` - Reset tournament
- `GET /api/agents` - List all discovered agents

### WebSocket Events (Emitted by Server)
- `tournament_started` - Tournament begins
- `phase_started` - New bracket phase
- `game_started` - New game starting
- `game_update` - Turn-by-turn updates
- `game_complete` - Game finished
- `bracket_complete` - Bracket finished
- `leaderboard_update` - Standings update
- `tournament_complete` - Final results

### WebSocket Events (Received by Server)
- `subscribe_game` - Subscribe to game updates
- `unsubscribe_game` - Unsubscribe from game

## Development

To run in development mode with hot reload:

**Backend** (no hot reload):
```bash
python tournament_server.py
```

**Frontend** (with hot reload):
```bash
cd frontend
npm run dev
```

## Building for Production

```bash
cd frontend
npm run build
# Outputs to frontend/dist/
```

## Credits

Built for Tron AI Tournament Competition 2025.


