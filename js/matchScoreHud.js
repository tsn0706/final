import { $ } from './dom.js';

function padRound(n) {
  return String(Math.max(1, Number(n) || 1)).padStart(2, '0');
}

export class MatchScoreHud {
  constructor({ match }) {
    this.match = match;
    this.root = $('match-score-hud');
    this.round = $('match-round-label');
    this.state = $('match-round-state');
    this.youScore = $('match-score-you');
    this.aiScore = $('match-score-ai');
    this.aiName = $('match-score-ai-name');
    this.prevYou = null;
    this.prevAi = null;
  }

  flashScore(side) {
    if (!this.root) return;
    this.root.classList.remove('score-updated-you', 'score-updated-ai');
    void this.root.offsetWidth;
    this.root.classList.add(side === 'you' ? 'score-updated-you' : 'score-updated-ai');
    setTimeout(() => this.root?.classList.remove('score-updated-you', 'score-updated-ai'), 500);
  }

  update() {
    if (!this.root || !this.match) return;
    const state = this.match.state;
    const hidden = !!state.inLobby || !!state.loadingActive;
    this.root.classList.toggle('hidden', hidden);
    if (hidden) return;

    const you = state.playerScore ?? 0;
    const ai = state.aiScore ?? 0;
    if (this.prevYou !== null && you !== this.prevYou) this.flashScore('you');
    if (this.prevAi !== null && ai !== this.prevAi) this.flashScore('ai');
    this.prevYou = you;
    this.prevAi = ai;

    this.round.textContent = `ROUND ${padRound(state.roundNumber)}`;
    this.youScore.textContent = you;
    this.aiScore.textContent = ai;
    this.aiName.textContent = state.selectedProfile?.shortName || state.selectedProfile?.name || this.match.ai.name || 'AI';

    const locked = !!state.roundLocked;
    this.root.classList.toggle('round-locked', locked);
    if (locked) {
      this.state.textContent = 'ROUND COMPLETE';
    } else {
      this.state.textContent = 'MATCH ACTIVE';
    }
  }
}
