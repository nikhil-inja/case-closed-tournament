import React from 'react';
import { useNavigate } from 'react-router-dom';
import '../styles/GameCard.css';

function GameCard({ game, isLive = true, isTBD = false }) {
  const navigate = useNavigate();

  const handleClick = () => {
    if (!isTBD) {
      navigate(`/game/${game.game_id}`);
    }
  };

  return (
    <div 
      className={`game-card ${isTBD ? 'tbd' : ''}`}
      onClick={handleClick}
      style={{ cursor: isTBD ? 'not-allowed' : 'pointer' }}
    >
      <div className="game-card-header">
        <span className={`game-status-badge ${isTBD ? 'tbd-badge' : 'live-badge'}`}>
          {isTBD ? 'TBD' : 'Live'}
        </span>
        {!isTBD && <span className="game-turn-count">Turn {game.turn || 0}</span>}
      </div>
      
      <div className="game-matchup">
        <div className="agent-display agent-1">
          <div className="agent-color-indicator red"></div>
          <span className="agent-name">{game.agent1?.name || game.agent1?.id || 'Agent 1'}</span>
        </div>
        
        <div className="vs-separator">VS</div>
        
        <div className="agent-display agent-2">
          <div className="agent-color-indicator blue"></div>
          <span className="agent-name">{game.agent2?.name || game.agent2?.id || 'Agent 2'}</span>
        </div>
      </div>
      
      <div className="game-card-footer">
        <span className="click-prompt">{isTBD ? 'Waiting to start...' : 'Click to watch →'}</span>
      </div>
    </div>
  );
}

export default GameCard;

