import React from 'react';
import '../styles/PhaseIndicator.css';

function PhaseIndicator({ phase, gamesCompleted, totalGames }) {
  const getPhaseDisplay = () => {
    switch (phase) {
      case 'bracket_a':
        return 'Bracket A - Round Robin';
      case 'bracket_b':
        return 'Bracket B - Round Robin';
      case 'finals':
        return 'Finals Round';
      case 'complete':
        return 'Tournament Complete';
      case 'idle':
      default:
        return 'Waiting to Start';
    }
  };

  const calculateProgress = () => {
    if (!totalGames || totalGames === 0) return 0;
    return Math.min(100, (gamesCompleted / totalGames) * 100);
  };

  const progress = calculateProgress();

  return (
    <div className="phase-indicator">
      <div className="phase-header">
        <h2 className="phase-title">{getPhaseDisplay()}</h2>
        {totalGames > 0 && phase !== 'complete' && (
          <span className="phase-progress-text">
            {gamesCompleted} / {totalGames} games
          </span>
        )}
      </div>
      
      {totalGames > 0 && phase !== 'complete' && (
        <div className="progress-bar-container">
          <div 
            className="progress-bar-fill" 
            style={{ width: `${progress}%` }}
          />
        </div>
      )}
      
      {phase === 'complete' && (
        <div className="phase-complete-badge">
          🏆 Tournament Finished!
        </div>
      )}
    </div>
  );
}

export default PhaseIndicator;


