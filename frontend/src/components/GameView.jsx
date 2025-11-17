import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import websocket from '../services/websocket';
import '../styles/GameView.css';

function GameView() {
  const { gameId } = useParams();
  const navigate = useNavigate();
  const [gameState, setGameState] = useState(null);
  const [winner, setWinner] = useState(null);

  useEffect(() => {
    // Subscribe to this game's updates
    websocket.subscribeToGame(gameId);

    // Listen for game updates
    const handleGameUpdate = (data) => {
      if (data.game_id === gameId) {
        setGameState(data);
      }
    };

    const handleGameComplete = (data) => {
      if (data.game_id === gameId) {
        setWinner(data.winner);
      }
    };

    websocket.on('game_update', handleGameUpdate);
    websocket.on('game_complete', handleGameComplete);

    // Cleanup
    return () => {
      websocket.off('game_update', handleGameUpdate);
      websocket.off('game_complete', handleGameComplete);
      websocket.unsubscribeFromGame(gameId);
    };
  }, [gameId]);

  const renderBoard = () => {
    if (!gameState || !gameState.board) {
      return <div className="board-loading">Loading game board...</div>;
    }

    const board = gameState.board;
    const agent1Head = gameState.agent1?.head;
    const agent2Head = gameState.agent2?.head;

    const arrowMap = {
      '0,-1': '↑',  // UP
      '0,1': '↓',   // DOWN
      '-1,0': '←',  // LEFT
      '1,0': '→',   // RIGHT
    };

    return (
      <div className="game-board">
        {board.map((row, y) => (
          <div key={y} className="board-row">
            {row.map((cell, x) => {
              const isAgent1Head = agent1Head && agent1Head[0] === x && agent1Head[1] === y;
              const isAgent2Head = agent2Head && agent2Head[0] === x && agent2Head[1] === y;
              
              let cellClass = 'board-cell';
              let content = '';

              if (isAgent1Head) {
                cellClass += ' agent1-head';
                content = 'H';
              } else if (isAgent2Head) {
                cellClass += ' agent2-head';
                content = 'H';
              } else if (cell === 1) {
                // Trail - we'll just show a filled cell
                // In a more sophisticated version, we'd calculate direction
                cellClass += ' trail';
                content = '●';
              } else {
                cellClass += ' empty';
              }

              return (
                <div key={`${x}-${y}`} className={cellClass}>
                  {content}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    );
  };

  return (
    <div className="game-view">
      <div className="game-view-header">
        <button className="back-button" onClick={() => navigate('/')}>
          ← Back to Dashboard
        </button>
        <h2 className="game-view-title">Game: {gameId}</h2>
      </div>

      <div className="game-view-content">
        <div className="agent-info-panel agent1-panel">
          <div className="agent-info-header">
            <div className="agent-color-indicator red"></div>
            <h3>Agent 1</h3>
          </div>
          {gameState?.agent1 && (
            <div className="agent-stats">
              <div className="stat-row">
                <span className="stat-label">Name:</span>
                <span className="stat-value">{gameState.agent1.name}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Trail Length:</span>
                <span className="stat-value">{gameState.agent1.trail_length}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Boosts:</span>
                <span className="stat-value">{gameState.agent1.boosts}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Status:</span>
                <span className={`stat-value ${gameState.agent1.alive ? 'alive' : 'dead'}`}>
                  {gameState.agent1.alive ? '✓ Alive' : '✗ Dead'}
                </span>
              </div>
            </div>
          )}
        </div>

        <div className="board-container">
          {renderBoard()}
          
          {gameState && (
            <div className="game-info">
              <div className="turn-counter">Turn: {gameState.turn || 0}</div>
              {winner && (
                <div className="winner-banner">
                  {winner === 'AGENT1_WIN' ? '🏆 Agent 1 Wins!' : 
                   winner === 'AGENT2_WIN' ? '🏆 Agent 2 Wins!' : 
                   '🤝 Draw!'}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="agent-info-panel agent2-panel">
          <div className="agent-info-header">
            <div className="agent-color-indicator blue"></div>
            <h3>Agent 2</h3>
          </div>
          {gameState?.agent2 && (
            <div className="agent-stats">
              <div className="stat-row">
                <span className="stat-label">Name:</span>
                <span className="stat-value">{gameState.agent2.name}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Trail Length:</span>
                <span className="stat-value">{gameState.agent2.trail_length}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Boosts:</span>
                <span className="stat-value">{gameState.agent2.boosts}</span>
              </div>
              <div className="stat-row">
                <span className="stat-label">Status:</span>
                <span className={`stat-value ${gameState.agent2.alive ? 'alive' : 'dead'}`}>
                  {gameState.agent2.alive ? '✓ Alive' : '✗ Dead'}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default GameView;


