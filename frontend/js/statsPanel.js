import { $ } from './dom.js';

export function formatMatchTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(safe / 60);
  const sec = Math.floor(safe % 60);
  const ms = Math.floor((safe - Math.floor(safe)) * 1000);
  return `${minutes}:${String(sec).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
}

export function formatMatchTimeParts(seconds) {
  const text = formatMatchTime(seconds);
  const dot = text.lastIndexOf('.');
  if (dot < 0) return { main: text, fraction: '' };
  return { main: text.slice(0, dot), fraction: text.slice(dot) };
}

export class StatsPanel {
  constructor({ player, ai, garbageMeters, getMatchStart, getElapsedSeconds, settings, getDeveloperSnapshot = null }) {
    this.player = player;
    this.ai = ai;
    this.garbageMeters = garbageMeters;
    this.getMatchStart = getMatchStart;
    this.getElapsedSeconds = getElapsedSeconds;
    this.settings = settings;
    this.getDeveloperSnapshot = typeof getDeveloperSnapshot === 'function' ? getDeveloperSnapshot : null;
    this.lastDrawAt = 0;
    this.drawIntervalMs = 100;
    this.lastText = new Map();
  }

  draw(now = performance.now()) {
    if (now - this.lastDrawAt < this.drawIntervalMs) return;
    this.lastDrawAt = now;
    const elapsed = this.getElapsedSeconds
      ? this.getElapsedSeconds()
      : Math.max(1, (performance.now() - this.getMatchStart()) / 1000);
    this.drawRotationDebug();
    for (const [prefix, g] of [['player', this.player], ['ai', this.ai]]) {
      const pps = g.piecesPlaced / elapsed;
      const attackTotal = g.totalAttack || 0;
      const apm = attackTotal / elapsed * 60;
      this.setText(`${prefix}-pieces`, g.piecesPlaced);
      this.setText(`${prefix}-pps`, `${pps.toFixed(2)}/S`);
      this.setText(`${prefix}-attack`, attackTotal);
      this.setText(`${prefix}-apm`, `${apm.toFixed(2)}/M`);
      this.drawTime(prefix, elapsed);
      this.drawClearStatus(prefix, g.lastClearStatus || []);
      this.setText(`${prefix}-status`, g.dead ? `${g.name} TOP OUT` : g.name);
      this.garbageMeters.update(prefix, g.pendingGarbageQueue || [], g.pendingGarbage);
    }
    this.updateDebugPanel(elapsed);
  }


  setText(id, value) {
    const el = $(id);
    if (!el) return;
    const text = String(value);
    if (this.lastText.get(id) === text) return;
    this.lastText.set(id, text);
    el.textContent = text;
  }

  drawTime(prefix, elapsed) {
    const timeEl = $(`${prefix}-time`);
    if (!timeEl) return;

    let mainEl = timeEl.querySelector('.time-main');
    let fractionEl = timeEl.querySelector('.time-fraction');
    if (!mainEl || !fractionEl) {
      timeEl.replaceChildren();
      mainEl = document.createElement('span');
      fractionEl = document.createElement('span');
      mainEl.className = 'time-main';
      fractionEl.className = 'time-fraction';
      timeEl.append(mainEl, fractionEl);
    }

    const time = formatMatchTimeParts(elapsed);
    if (mainEl.textContent !== time.main) mainEl.textContent = time.main;
    if (fractionEl.textContent !== time.fraction) fractionEl.textContent = time.fraction;
  }

  drawClearStatus(prefix, tags) {
    const el = $(`${prefix}-clear-status`);
    if (!el) return;
    const safeTags = Array.isArray(tags) ? tags.slice(0, 3) : [];
    const key = safeTags.map(tag => `${tag.type}:${tag.text}`).join('|');
    if (this.lastText.get(`${prefix}-clear-status`) === key) return;
    this.lastText.set(`${prefix}-clear-status`, key);

    el.replaceChildren();
    el.classList.toggle('is-empty', safeTags.length === 0);

    for (const tag of safeTags) {
      const badge = document.createElement('span');
      badge.className = `clear-status-badge clear-status-badge--${tag.type || 'clear'}`;
      badge.textContent = tag.text || '';
      el.appendChild(badge);
    }
  }

  drawRotationDebug() {
    const el = $('rotation-debug');
    if (!el || !this.player.current) return;
    const k = this.player.current.lastKick;
    if (!k) {
      el.textContent = `ROT: ${this.player.current.piece} rot=${this.player.current.rot} kick=- grounded=${this.player.grounded()}`;
      return;
    }
    el.textContent = `ROT: ${this.player.current.piece} ${k.from}>${k.to} test#${k.index} dx=${k.dx} dy=${k.dy}${k.is180 ? ' 180' : ''} grounded=${this.player.grounded()}`;
  }

  getDebugSnapshot(elapsed) {
    const safeElapsed = Math.max(1, Number(elapsed) || 1);
    const fmt = (g) => [
      `PPS: ${(g.piecesPlaced / safeElapsed).toFixed(2)}`,
      `Pieces: ${g.piecesPlaced}`,
      `Combo: ${g.combo}`,
      `B2B: ${g.b2b ? 'ON' : 'OFF'} (${g.b2bCount || 0})`,
      `Last Attack: ${g.lastAttack}`,
      `Pending: ${g.pendingGarbage}`,
      `Queue: [${(g.pendingGarbageQueue || []).join(', ')}]`,
      `Dead: ${g.dead}`,
    ].join('\n');

    return {
      you: fmt(this.player),
      ai: fmt(this.ai),
      settings: [
        `DAS: ${this.settings.dasMs}ms`,
        `ARR: ${this.settings.arrMs}ms`,
        `SDF: ${this.settings.sdfMode}`,
        `Gravity: ${this.settings.gravityMs}ms`,
        `LockDelay: ${this.settings.lockDelayMs}ms`,
        `AI PPS Limit: ${this.settings.aiPps}`,
      ].join('\n'),
      developer: this.getDeveloperSnapshot ? this.getDeveloperSnapshot() : '',
    };
  }

  updateDebugPanel(elapsed) {
    const panel = $('debug-panel');
    if (!panel || panel.classList.contains('collapsed') || panel.classList.contains('debug-opening')) return;

    const snapshot = this.getDebugSnapshot(elapsed);
    const you = $('debug-you');
    const ai = $('debug-ai');
    const settings = $('debug-settings');
    const developer = $('debug-developer');
    if (you) you.textContent = snapshot.you;
    if (ai) ai.textContent = snapshot.ai;
    if (settings) settings.textContent = snapshot.settings;
    if (developer) developer.textContent = snapshot.developer;
  }
}
