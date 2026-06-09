function centerOf(el, anchor = 'center') {
  const r = el.getBoundingClientRect();
  if (anchor === 'top') return { x: r.left + r.width / 2, y: r.top + Math.max(8, r.height * 0.10) };
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

function drawBeam(root, from, to, className, delay = 0) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy);
  const angle = Math.atan2(dy, dx) * 180 / Math.PI;
  const beam = document.createElement('div');
  beam.className = `match-end-beam ${className}`;
  beam.style.left = `${from.x}px`;
  beam.style.top = `${from.y}px`;
  beam.style.width = `${length}px`;
  beam.style.setProperty('--beam-angle', `${angle}deg`);
  beam.style.transform = `rotate(${angle}deg) scaleX(0)`;
  beam.style.animationDelay = `${delay}ms`;
  root.appendChild(beam);
  return beam;
}

function drawBurst(root, point, className, delay = 0) {
  const burst = document.createElement('div');
  burst.className = `match-end-burst ${className}`;
  burst.style.left = `${point.x}px`;
  burst.style.top = `${point.y}px`;
  burst.style.animationDelay = `${delay}ms`;
  root.appendChild(burst);
  return burst;
}

export class MatchEndEffect {
  constructor({ scoreHudId = 'match-score-hud' } = {}) {
    this.scoreHudId = scoreHudId;
    this.root = document.createElement('div');
    this.root.className = 'match-end-effect hidden';
    this.root.setAttribute('aria-hidden', 'true');
    document.body.appendChild(this.root);
    this.timerIds = [];
    this.running = false;
    this.onScoreImpact = null;
    this.scoreImpacted = false;
  }

  clear() {
    for (const id of this.timerIds) clearTimeout(id);
    this.timerIds = [];
    this.running = false;
    this.onScoreImpact = null;
    this.scoreImpacted = false;
    this.root.classList.add('hidden');
    this.root.replaceChildren();
    document.getElementById(this.scoreHudId)?.classList.remove('score-receive', 'score-receive-player', 'score-receive-ai');
    document.querySelectorAll('.board-shell.energy-winner, .board-shell.energy-loser').forEach(el => {
      el.classList.remove('energy-winner', 'energy-loser');
    });
  }

  schedule(fn, delay) {
    const id = setTimeout(fn, delay);
    this.timerIds.push(id);
    return id;
  }

  fireScoreImpact(winner) {
    if (this.scoreImpacted) return;
    this.scoreImpacted = true;
    if (typeof this.onScoreImpact === 'function') this.onScoreImpact();
    const scoreHud = document.getElementById(this.scoreHudId);
    if (scoreHud) {
      scoreHud.classList.add('score-receive', winner === 'player' ? 'score-receive-player' : 'score-receive-ai');
      this.schedule(() => scoreHud.classList.remove('score-receive', 'score-receive-player', 'score-receive-ai'), 390);
    }
  }

  play({ winner = 'player', loser = 'ai', onScoreImpact = null } = {}) {
    this.clear();
    this.running = true;
    this.onScoreImpact = onScoreImpact;
    const loserBoard = document.getElementById(`${loser}-board`);
    const winnerBoard = document.getElementById(`${winner}-board`);
    const scoreHud = document.getElementById(this.scoreHudId);
    if (!loserBoard || !winnerBoard || !scoreHud) return;

    const loserShell = loserBoard.closest('.board-shell');
    const winnerShell = winnerBoard.closest('.board-shell');
    loserShell?.classList.add('energy-loser');
    winnerShell?.classList.add('energy-winner');

    this.root.classList.remove('hidden');
    const loserPoint = centerOf(loserBoard, 'center');
    const winnerPoint = centerOf(winnerBoard, 'top');
    const scorePoint = centerOf(scoreHud, 'center');

    drawBurst(this.root, loserPoint, 'loss-drain', 80);
    drawBeam(this.root, loserPoint, winnerPoint, 'drain-beam', 180);
    drawBurst(this.root, winnerPoint, 'winner-charge', 470);
    drawBeam(this.root, winnerPoint, scorePoint, 'score-beam', 690);
    drawBurst(this.root, scorePoint, 'score-impact', 900);

    this.schedule(() => this.fireScoreImpact(winner), 910);
    this.schedule(() => this.clear(), 1500);
  }
}
