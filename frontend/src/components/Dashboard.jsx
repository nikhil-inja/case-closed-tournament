import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import PhaseIndicator from './PhaseIndicator';
import GameCard from './GameCard';
import Leaderboard from './Leaderboard';
import Podium from './Podium';
import websocket from '../services/websocket';
import '../styles/Dashboard.css';

function Dashboard() {
  const navigate = useNavigate();
  const [tournamentStatus, setTournamentStatus] = useState('idle');
  const [phase, setPhase] = useState('idle');
  const [activeGames, setActiveGames] = useState([]);
  const [leaderboard, setLeaderboard] = useState([]);
  const [podium, setPodium] = useState(null);
  const [gamesCompleted, setGamesCompleted] = useState(0);
  const [totalGames, setTotalGames] = useState(0);
  const [currentRound, setCurrentRound] = useState('');

  useEffect(() => {
    // Connect to WebSocket
    websocket.connect();

    // Fetch initial status immediately
    fetchStatus();
    
    // Poll status less frequently (every 5 seconds) to avoid conflicts with WebSocket
    // Only used to recover state when navigating back to dashboard
    const statusInterval = setInterval(fetchStatus, 5000);

    // Set up WebSocket listeners
    websocket.on('tournament_started', (data) => {
      console.log('Tournament started:', data);
      setTournamentStatus('running');
      setPhase('bracket_a');
      setCurrentRound('Bracket A Round Robin');
    });

    websocket.on('phase_started', (data) => {
      console.log('Phase started:', data);
      setPhase(data.phase);
      setCurrentRound(data.bracket_name);
      setTotalGames(data.total_games);
      setGamesCompleted(0);
      setActiveGames([]);
    });

    websocket.on('game_started', (game) => {
      console.log('Game started:', game);
      setActiveGames(prev => {
        // Check if game already exists
        if (prev.find(g => g.game_id === game.game_id)) {
          return prev;
        }
        return [...prev, game];
      });
    });

    websocket.on('game_update', (data) => {
      // Update game in active games list
      setActiveGames(prev => 
        prev.map(game => 
          game.game_id === data.game_id 
            ? { ...game, turn: data.turn, board: data.board, agent1: data.agent1, agent2: data.agent2 }
            : game
        )
      );
    });

    websocket.on('game_complete', (game) => {
      console.log('Game complete:', game);
      setActiveGames(prev => prev.filter(g => g.game_id !== game.game_id));
      setGamesCompleted(prev => prev + 1);
    });

    websocket.on('leaderboard_update', (data) => {
      console.log('Leaderboard update:', data);
      setLeaderboard(data.leaderboard || []);
      if (data.games_completed !== undefined) {
        setGamesCompleted(data.games_completed);
      }
      if (data.total_games !== undefined) {
        setTotalGames(data.total_games);
      }
    });

    websocket.on('bracket_complete', (data) => {
      console.log('Bracket complete:', data);
      setLeaderboard(data.standings || []);
      setActiveGames([]);
    });

    websocket.on('tournament_complete', (data) => {
      console.log('Tournament complete:', data);
      setTournamentStatus('complete');
      setPhase('complete');
      setPodium(data.podium || []);
      setActiveGames([]);
    });

    websocket.on('tournament_reset', () => {
      console.log('Tournament reset');
      resetState();
    });

    // Cleanup
    return () => {
      if (statusInterval) clearInterval(statusInterval);
      websocket.off('tournament_started');
      websocket.off('phase_started');
      websocket.off('game_started');
      websocket.off('game_update');
      websocket.off('game_complete');
      websocket.off('leaderboard_update');
      websocket.off('bracket_complete');
      websocket.off('tournament_complete');
      websocket.off('tournament_reset');
    };
  }, []);

  const fetchStatus = async () => {
    try {
      const response = await fetch('/api/tournament/status');
      const data = await response.json();
      
      // Polling is only for state recovery after navigation
      // Prefer WebSocket updates during active play
      
      // Always safe to update these
      if (data.status) {
        setTournamentStatus(data.status);
      }
      if (data.phase) {
        setPhase(data.phase);
      }
      if (data.current_round) {
        setCurrentRound(data.current_round);
      }
      if (data.podium) {
        setPodium(data.podium);
      }
      
      // For arrays, only update if the polled data has MORE items
      // This prevents empty responses from clearing good WebSocket data
      setActiveGames(prev => {
        if (!data.active_games) return prev;
        if (data.active_games.length > prev.length) return data.active_games;
        if (prev.length === 0) return data.active_games; // Recover from empty state
        return prev; // Keep existing data
      });
      
      setLeaderboard(prev => {
        if (!data.leaderboard) return prev;
        if (data.leaderboard.length > prev.length) return data.leaderboard;
        if (prev.length === 0 && data.leaderboard.length > 0) return data.leaderboard;
        return prev;
      });
      
    } catch (error) {
      console.error('Failed to fetch status:', error);
    }
  };

  const startTournament = async () => {
    try {
      const response = await fetch('/api/tournament/start', {
        method: 'POST'
      });
      const data = await response.json();
      
      if (data.status === 'started') {
        console.log('Tournament started successfully');
      } else if (data.error) {
        alert(`Error: ${data.error}`);
      }
    } catch (error) {
      console.error('Failed to start tournament:', error);
      alert('Failed to start tournament. Make sure the server is running.');
    }
  };

  const resetTournament = async () => {
    try {
      await fetch('/api/tournament/reset', {
        method: 'POST'
      });
      resetState();
    } catch (error) {
      console.error('Failed to reset tournament:', error);
    }
  };

  const resetState = () => {
    setTournamentStatus('idle');
    setPhase('idle');
    setActiveGames([]);
    setLeaderboard([]);
    setPodium(null);
    setGamesCompleted(0);
    setTotalGames(0);
    setCurrentRound('');
  };

  // Show podium if tournament is complete
  if (tournamentStatus === 'complete' && podium) {
    return (
      <div className="dashboard">
        <Podium podium={podium} onRestart={resetTournament} />
      </div>
    );
  }

  return (
    <div className="dashboard">
      <div className="dashboard-header">
        <h1 className="dashboard-title">🏁 Tron Tournament Dashboard</h1>
        
        {tournamentStatus === 'idle' && (
          <button className="start-button" onClick={startTournament}>
            ▶️ Start Tournament
          </button>
        )}
        
        {tournamentStatus === 'running' && (
          <button className="reset-button" onClick={resetTournament}>
            🔄 Reset Tournament
          </button>
        )}
      </div>

      <PhaseIndicator 
        phase={phase} 
        gamesCompleted={gamesCompleted}
        totalGames={totalGames}
      />

      <div className="dashboard-content">
        <div className="games-section">
          {activeGames.length === 0 && tournamentStatus === 'running' ? (
            <div className="no-games">
              <p>Preparing next batch of games...</p>
            </div>
          ) : activeGames.length === 0 && tournamentStatus === 'idle' ? (
            <div className="no-games">
              <p>Click "Start Tournament" to begin</p>
            </div>
          ) : (
            <div className="games-grid">
              {(() => {
                // Separate live and TBD games
                const liveGames = activeGames.filter(game => game.turn !== undefined && game.turn > 0);
                const tbdGames = activeGames.filter(game => !game.turn || game.turn === 0);
                
                // Sort live games to top
                const sortedGames = [...liveGames, ...tbdGames];
                
                return sortedGames.map(game => {
                  const isLive = game.turn !== undefined && game.turn > 0;
                  return (
                    <GameCard 
                      key={game.game_id} 
                      game={game} 
                      isLive={isLive}
                      isTBD={!isLive}
                    />
                  );
                });
              })()}
            </div>
          )}
        </div>

        <div className="leaderboard-section">
          <Leaderboard leaderboard={leaderboard} phase={phase} />
        </div>
      </div>
    </div>
  );
}

export default Dashboard;

