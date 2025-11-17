import React, { useState } from 'react';
import '../styles/Leaderboard.css';

function Leaderboard({ leaderboard, phase }) {
  const [sortBy, setSortBy] = useState('rank');

  const sortedLeaderboard = [...(leaderboard || [])].sort((a, b) => {
    switch (sortBy) {
      case 'rank':
        return a.rank - b.rank;
      case 'wins':
        return b.wins - a.wins;
      case 'losses':
        return a.losses - b.losses;
      case 'win_rate':
        return (b.win_rate || 0) - (a.win_rate || 0);
      default:
        return 0;
    }
  });

  const getRowClass = (agent) => {
    if (phase === 'finals' || phase === 'complete') {
      if (agent.rank <= 3) return 'qualifier';
    } else {
      if (agent.rank <= 6) return 'qualifier';
      if (agent.rank === 7) return 'bubble';
    }
    return '';
  };

  return (
    <div className="leaderboard">
      <div className="leaderboard-header">
        <h3>Leaderboard</h3>
        <div className="sort-controls">
          <select 
            value={sortBy} 
            onChange={(e) => setSortBy(e.target.value)}
            className="sort-select"
          >
            <option value="rank">Sort by Rank</option>
            <option value="wins">Sort by Wins</option>
            <option value="losses">Sort by Losses</option>
            <option value="win_rate">Sort by Win Rate</option>
          </select>
        </div>
      </div>

      <div className="leaderboard-table-container">
        <table className="leaderboard-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Agent</th>
              <th>W</th>
              <th>L</th>
              <th>Pts</th>
              <th>Win %</th>
            </tr>
          </thead>
          <tbody>
            {sortedLeaderboard.length === 0 ? (
              <tr>
                <td colSpan="6" className="empty-state">
                  No data yet. Start the tournament!
                </td>
              </tr>
            ) : (
              sortedLeaderboard.map((agent) => (
                <tr key={agent.agent_id} className={getRowClass(agent)}>
                  <td className="rank-cell">
                    {agent.rank <= 3 && (phase === 'finals' || phase === 'complete') ? (
                      <span className="medal">
                        {agent.rank === 1 ? '🥇' : agent.rank === 2 ? '🥈' : '🥉'}
                      </span>
                    ) : (
                      agent.rank
                    )}
                  </td>
                  <td className="agent-cell">{agent.agent_id}</td>
                  <td>{agent.wins}</td>
                  <td>{agent.losses}</td>
                  <td>{agent.points?.toFixed(1) || '0.0'}</td>
                  <td>{((agent.win_rate || 0) * 100).toFixed(0)}%</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {(phase === 'bracket_a' || phase === 'bracket_b') && (
        <div className="leaderboard-legend">
          <div className="legend-item">
            <span className="legend-color qualifier"></span>
            <span>Top 6 (Qualifies)</span>
          </div>
          <div className="legend-item">
            <span className="legend-color bubble"></span>
            <span>Bubble</span>
          </div>
        </div>
      )}
    </div>
  );
}

export default Leaderboard;


