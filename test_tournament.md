# Tournament Integration Testing Guide

## Pre-Test Checklist

- [ ] Python 3.12 venv is activated
- [ ] All dependencies installed (`pip install -r requirements.txt requirements_tournament.txt`)
- [ ] Node.js 18+ installed
- [ ] Frontend dependencies installed (`cd frontend && npm install`)
- [ ] At least 8 agents in `players/` folder (for minimal test)
- [ ] Required helper modules in `player_utils/` folders

## Test 1: Backend Components

### 1.1 Test Agent Discovery

```bash
python agent_manager.py
```

**Expected Output:**
- Discovers all agents in `players/` folder
- Shows agent names and assigned ports
- Attempts to start first 4 agents from Bracket A
- Health checks pass for at least some agents
- Gracefully shuts down test agents

**Success Criteria:**
- ✓ All agents discovered
- ✓ At least 2 agents start successfully
- ✓ Health checks complete within 15s
- ✓ No Python exceptions

### 1.2 Test Tournament Engine

```bash
python tournament_engine.py
```

**Expected Output:**
- Discovers and splits agents into brackets
- Starts Bracket A agents
- Runs round-robin games
- Shows game results
- Shuts down Bracket A
- Starts Bracket B agents
- Runs Bracket B round-robin
- Identifies finalists
- Runs finals
- Shows final podium

**Success Criteria:**
- ✓ All phases complete without errors
- ✓ Games run concurrently (6 at a time by default)
- ✓ Leaderboard updates correctly
- ✓ Finalists selected correctly (top 6 per bracket)
- ✓ Podium shows top 3 overall

**Note**: This test runs the full tournament WITHOUT the frontend.

## Test 2: Server & WebSocket Communication

### 2.1 Start Tournament Server

```bash
python tournament_server.py
```

**Expected Output:**
```
============================================================
Tournament Server Starting
============================================================
Server will run on http://localhost:5000
Frontend should connect to ws://localhost:5000
============================================================
```

**Success Criteria:**
- ✓ Server starts on port 5000
- ✓ No binding errors
- ✓ Ready to accept connections

### 2.2 Test REST API

In another terminal, test the API:

```bash
# Get status
curl http://localhost:5000/api/tournament/status

# List agents
curl http://localhost:5000/api/agents

# Start tournament (keep server running for this)
curl -X POST http://localhost:5000/api/tournament/start
```

**Success Criteria:**
- ✓ Status endpoint returns JSON
- ✓ Agents endpoint lists discovered agents
- ✓ Start endpoint initiates tournament

## Test 3: Frontend Components

### 3.1 Start Frontend Dev Server

```bash
cd frontend
npm run dev
```

**Expected Output:**
```
VITE v5.x.x ready in xxx ms

➜  Local:   http://localhost:5173/
➜  Network: http://192.168.x.x:5173/
```

**Success Criteria:**
- ✓ Server starts on port 5173
- ✓ No build errors
- ✓ No dependency errors

### 3.2 Open in Browser

Navigate to `http://localhost:5173`

**Visual Checks:**
- ✓ Dashboard loads
- ✓ Phase indicator shows "Waiting to Start"
- ✓ "Start Tournament" button visible
- ✓ Empty leaderboard displays
- ✓ No console errors in browser DevTools

## Test 4: Full System Integration

### 4.1 Setup (8 Agent Test)

1. Edit `tournament_config.yaml`:
   ```yaml
   brackets:
     bracket_a_size: 4
     bracket_b_size: 4
     finalists_per_bracket: 2
   ```

2. Ensure first 8 agents in `players/` are functional

### 4.2 Run Full Test

1. **Start Backend**: `python tournament_server.py`
2. **Start Frontend**: `cd frontend && npm run dev` (new terminal)
3. **Open Browser**: Navigate to `http://localhost:5173`
4. **Start Tournament**: Click "Start Tournament" button

### 4.3 Observe Bracket A

**Monitor Backend Terminal:**
- [ ] "Starting Bracket A" message
- [ ] Agents starting (PIDs shown)
- [ ] Health checks passing
- [ ] Games starting in batches
- [ ] Game results printing

**Monitor Frontend Browser:**
- [ ] Phase indicator changes to "Bracket A Round Robin"
- [ ] Active games appear as cards
- [ ] Game cards show agent names
- [ ] Leaderboard populates with standings
- [ ] Progress bar updates

**Click a Game Card:**
- [ ] Navigates to game view
- [ ] Board renders with colored cells
- [ ] Agent panels show stats
- [ ] Turn counter increments
- [ ] Back button works

### 4.4 Observe Bracket B

**After Bracket A completes:**
- [ ] Backend shuts down Bracket A agents
- [ ] Backend starts Bracket B agents
- [ ] Phase indicator changes to "Bracket B Round Robin"
- [ ] New games appear
- [ ] Leaderboard updates for Bracket B agents

### 4.5 Observe Finals

**After Bracket B completes:**
- [ ] Backend identifies top 2 from each bracket (4 finalists)
- [ ] Backend reassigns ports and starts finalists
- [ ] Phase indicator changes to "Finals"
- [ ] Finals games run
- [ ] Leaderboard shows all 4 finalists

### 4.6 Verify Podium

**After finals complete:**
- [ ] Tournament phase changes to "Complete"
- [ ] Podium displays automatically
- [ ] 1st place shown with 🥇
- [ ] 2nd place shown with 🥈
- [ ] 3rd place shown with 🥉
- [ ] Stats are accurate (wins, losses, points)
- [ ] "Run Tournament Again" button present

### 4.7 Test Reset

1. Click "Run Tournament Again" button
2. Verify:
   - [ ] Dashboard returns to initial state
   - [ ] All agents shut down
   - [ ] Can start new tournament

## Test 5: Concurrent Games Verification

While tournament is running with active games:

1. Open Browser DevTools → Network tab
2. Filter by "WS" (WebSocket)
3. Verify:
   - [ ] WebSocket connection established
   - [ ] `game_update` events streaming
   - [ ] Multiple games updating simultaneously
   - [ ] No connection drops

## Test 6: Error Handling

### 6.1 Agent Failure Test

1. Kill one agent mid-tournament: `taskkill /F /PID <agent_pid>`
2. Verify:
   - [ ] Tournament continues
   - [ ] Failed agent marked as loss
   - [ ] No system crash

### 6.2 Network Interruption Test

1. While games are running, refresh browser
2. Verify:
   - [ ] Page reloads
   - [ ] WebSocket reconnects
   - [ ] Current state displays

## Expected Timing (8 Agents)

- Bracket A (6 games): ~3-5 minutes
- Bracket B (6 games): ~3-5 minutes
- Finals (6 games): ~3-5 minutes
- **Total**: ~10-15 minutes

## Expected Timing (35 Agents - Full Tournament)

- Bracket A (153 games): ~10-15 minutes
- Bracket B (136 games): ~10-15 minutes
- Finals (66 games): ~8-10 minutes
- **Total**: ~30-40 minutes

## Common Issues & Fixes

### Issue: Agent fails health check
**Fix**: Check agent's Flask endpoints are working. Test manually:
```bash
curl http://localhost:5008/
```

### Issue: Frontend can't connect to backend
**Fix**: Ensure backend is running first. Check CORS is enabled.

### Issue: Games don't progress
**Fix**: Check agent logs for errors. Verify agents respond to `/send-move` endpoint.

### Issue: Port already in use
**Fix**: 
```powershell
# Kill processes on ports
Get-NetTCPConnection -LocalPort 5000,5008,5009 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess | ForEach-Object { Stop-Process -Id $_ -Force }
```

## Success Criteria Summary

✅ **All Tests Pass If:**
1. Backend discovers all agents
2. Tournament engine runs full cycle
3. Server starts and accepts connections
4. Frontend loads without errors
5. Full integration test completes
6. Podium displays correct winners
7. Reset functionality works
8. No crashes or unhandled exceptions

## Next Steps After Testing

Once all tests pass:
1. Scale up to full 35 agents
2. Run multiple tournaments for reliability testing
3. Monitor resource usage during full tournament
4. Gather feedback on UI/UX
5. Optimize concurrent game count if needed


