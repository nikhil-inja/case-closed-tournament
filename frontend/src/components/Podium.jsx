import React from 'react';
import '../styles/Podium.css';

function Podium({ podium, onRestart }) {
  if (!podium || podium.length === 0) {
    return (
      <div className="podium-container">
        <div className="podium-empty">
          <p>No tournament results yet.</p>
        </div>
      </div>
    );
  }

  const getPlace = (rank) => {
    const agent = podium.find(a => a.rank === rank);
    return agent || null;
  };

  const first = getPlace(1);
  const second = getPlace(2);
  const third = getPlace(3);

  return (
    <div className="podium-container">
      <div className="podium-header">
        <h1 className="podium-title">🏆 Tournament Complete! 🏆</h1>
        <p className="podium-subtitle">Congratulations to all participants!</p>
      </div>

      <div className="podium-display">
        {/* Second Place */}
        {second && (
          <div className="podium-place second">
            <div className="place-content">
              <div className="medal">🥈</div>
              <div className="place-label">2nd Place</div>
              <div className="agent-name">{second.agent_id}</div>
              <div className="agent-stats">
                <span>{second.wins}W - {second.losses}L</span>
                <span className="points">{second.points?.toFixed(1)} pts</span>
              </div>
            </div>
            <div className="pedestal second-pedestal">2</div>
          </div>
        )}

        {/* First Place */}
        {first && (
          <div className="podium-place first">
            <div className="place-content">
              <div className="medal winner">🥇</div>
              <div className="place-label">Champion</div>
              <div className="agent-name winner">{first.agent_id}</div>
              <div className="agent-stats">
                <span>{first.wins}W - {first.losses}L</span>
                <span className="points">{first.points?.toFixed(1)} pts</span>
              </div>
            </div>
            <div className="pedestal first-pedestal">1</div>
          </div>
        )}

        {/* Third Place */}
        {third && (
          <div className="podium-place third">
            <div className="place-content">
              <div className="medal">🥉</div>
              <div className="place-label">3rd Place</div>
              <div className="agent-name">{third.agent_id}</div>
              <div className="agent-stats">
                <span>{third.wins}W - {third.losses}L</span>
                <span className="points">{third.points?.toFixed(1)} pts</span>
              </div>
            </div>
            <div className="pedestal third-pedestal">3</div>
          </div>
        )}
      </div>

      <div className="podium-actions">
        <button className="restart-button" onClick={onRestart}>
          🔄 Run Tournament Again
        </button>
      </div>
    </div>
  );
}

export default Podium;


