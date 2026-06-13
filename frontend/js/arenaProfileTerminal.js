import { $ } from './dom.js';
import { ppsSegments } from './settingsTerminal.js';

const SEGMENTS = 10;
const PROFILE_BOOT_STAGGER = 90;
const MIN_AI_PPS = 0.8;
const MAX_AI_PPS = 8;

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function clamp(value, min, max, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function formatPps(value) {
  const n = clamp(value, MIN_AI_PPS, MAX_AI_PPS, 1.5);
  return Number(n.toFixed(2)).toString();
}

function chargeCount(value) {
  return ppsSegments(clamp(value, MIN_AI_PPS, MAX_AI_PPS, 1.5), SEGMENTS);
}

function profileMeta(profile) {
  if (profile?.meta) {
    return {
      type: profile.meta.type || 'EXPERIMENTAL MODEL',
      style: profile.meta.style || 'TRAINING',
      tspin: profile.meta.tspin || 'UNKNOWN',
    };
  }
  switch (profile?.id) {
    case 'no-tspin':
      return { type: 'SPRINT TRAINER', style: 'STACKING / TETRIS', tspin: 'DISABLED' };
    case 'cheese-digger':
      return { type: 'DOWNSTACK SPECIALIST', style: 'CHEESE DIGGING', tspin: 'LIMITED' };
    case 'cold-clear':
      return { type: 'REFERENCE AI', style: 'BALANCED / ALL-SPIN', tspin: 'ENABLED' };
    default:
      return { type: 'EXPERIMENTAL MODEL', style: 'TRAINING', tspin: 'UNKNOWN' };
  }
}

export class ArenaProfileTerminal {
  constructor({ settings, onPpsCommit }) {
    this.settings = settings;
    this.onPpsCommit = onPpsCommit;
    this.selected = null;
    this.bootToken = 0;
    this.editing = false;
    this.editBuffer = '';
    this.boundKeyHandler = this.handleKeyDown.bind(this);
    this.boundPointerHandler = this.handleGlobalPointerDown.bind(this);
  }

  init() {
    this.root = document.querySelector('.arena-detail');
    this.status = $('arena-detail-status');
    this.name = $('arena-detail-name');
    this.subtitle = $('arena-detail-subtitle');
    this.description = $('arena-detail-description');
    this.metaType = $('arena-meta-type');
    this.metaStyle = $('arena-meta-style');
    this.metaTspin = $('arena-meta-tspin');
    this.ppsLine = $('arena-pps-line');
    this.ppsValue = $('arena-pps-value');
    this.ppsCursor = $('arena-pps-cursor');
    this.ppsCharge = $('arena-pps-charge');
    this.startButton = $('btn-arena-start');

    this.ppsCells = [];
    if (this.ppsCharge) {
      this.ppsCharge.innerHTML = '';
      this.ppsCells = Array.from({ length: SEGMENTS }, () => {
        const cell = document.createElement('i');
        this.ppsCharge.appendChild(cell);
        return cell;
      });
    }

    window.addEventListener('headtris:aiPpsChanged', (event) => {
      if (event.detail?.source === 'arena') return;
      if (!this.editing) this.renderPpsStatic();
    });

    this.ppsLine?.addEventListener('dblclick', (event) => {
      event.preventDefault();
      event.stopPropagation();
      this.beginPpsEdit();
    });

    this.renderPpsStatic();
  }

  getPpsValue() {
    return clamp(this.settings.aiPps, MIN_AI_PPS, MAX_AI_PPS, 1.5);
  }

  setPpsValue(value, { syncSettingsPanel = true } = {}) {
    const next = clamp(value, MIN_AI_PPS, MAX_AI_PPS, 1.5);
    this.settings.aiPps = next;
    this.settings.save();
    if (syncSettingsPanel) {
      const settingsInput = $('ai-pps-input');
      const settingsValue = $('ai-pps-value');
      if (settingsInput) settingsInput.value = String(next);
      if (settingsValue) settingsValue.textContent = formatPps(next);
    }
    this.onPpsCommit?.(next);
    window.dispatchEvent(new CustomEvent('headtris:aiPpsChanged', { detail: { value: next, source: 'arena' } }));
    return next;
  }

  renderPpsStatic() {
    const value = this.getPpsValue();
    if (this.ppsValue) this.ppsValue.textContent = formatPps(value);
    if (this.ppsCursor) this.ppsCursor.hidden = true;
    this.setCharge(chargeCount(value));
  }

  setCharge(count) {
    this.ppsCells.forEach((cell, index) => cell.classList.toggle('filled', index < count));
  }

  clearCharge() {
    this.ppsCells.forEach(cell => cell.classList.remove('filled'));
  }

  async animateCharge(value, token = this.bootToken) {
    const target = chargeCount(value);
    this.clearCharge();
    for (let i = 0; i < target; i += 1) {
      if (token !== this.bootToken) return;
      this.ppsCells[i]?.classList.add('filled');
      await sleep(28);
    }
  }

  async typeInto(el, text, token = this.bootToken, speed = 18) {
    if (!el) return;
    el.textContent = '';
    const source = String(text || '');
    for (let i = 0; i < source.length; i += 1) {
      if (token !== this.bootToken) return;
      el.textContent += source[i];
      await sleep(speed);
    }
  }

  async loadProfile(profile) {
    this.selected = profile;
    const token = ++this.bootToken;
    this.endPpsEdit({ keepValue: true });
    const meta = profileMeta(profile);

    this.root?.classList.remove('arena-profile-booted');
    this.root?.classList.add('arena-profile-loading');
    document.querySelectorAll('.arena-profile-module').forEach((module, index) => {
      module.classList.remove('boot-in');
      module.style.setProperty('--boot-delay', `${index * PROFILE_BOOT_STAGGER}ms`);
    });

    this.status.textContent = 'PROFILE LOADING...';
    this.status.classList.remove('locked');
    this.startButton.disabled = true;
    this.startButton.textContent = 'SYNCING...';
    this.startButton.classList.remove('deploying');

    const modules = Array.from(document.querySelectorAll('.arena-profile-module'));
    modules.forEach((module, index) => {
      window.setTimeout(() => {
        if (token === this.bootToken) module.classList.add('boot-in');
      }, index * PROFILE_BOOT_STAGGER);
    });

    await sleep(40);
    if (token !== this.bootToken) return;
    this.status.textContent = profile.locked ? 'LOCKED' : 'STATUS : READY';
    this.status.classList.toggle('locked', profile.locked);
    this.startButton.disabled = profile.locked;
    this.startButton.textContent = profile.locked ? 'LOCKED' : 'DEPLOY AI';

    this.typeInto(this.name, profile.name, token, 16);
    await sleep(80);
    this.typeInto(this.subtitle, profile.subtitle, token, 14);
    await sleep(100);
    this.typeInto(this.metaType, meta.type, token, 10);
    await sleep(70);
    this.typeInto(this.metaStyle, meta.style, token, 10);
    await sleep(70);
    this.typeInto(this.metaTspin, meta.tspin, token, 10);
    await sleep(70);
    this.typeInto(this.description, profile.description, token, 8);

    await sleep(170);
    if (token !== this.bootToken) return;
    if (this.ppsValue) this.ppsValue.textContent = formatPps(this.getPpsValue());
    this.animateCharge(this.getPpsValue(), token);
    this.root?.classList.add('arena-profile-booted');
  }

  beginPpsEdit() {
    if (!this.ppsLine || this.selected?.locked) return;
    this.editing = true;
    this.editBuffer = formatPps(this.getPpsValue());
    this.ppsLine.classList.add('editing');
    if (this.ppsValue) this.ppsValue.textContent = this.editBuffer;
    if (this.ppsCursor) this.ppsCursor.hidden = false;
    this.clearCharge();
    document.addEventListener('keydown', this.boundKeyHandler);
    document.addEventListener('pointerdown', this.boundPointerHandler, true);
  }

  endPpsEdit({ keepValue = false } = {}) {
    this.editing = false;
    this.ppsLine?.classList.remove('editing');
    if (this.ppsCursor) this.ppsCursor.hidden = true;
    document.removeEventListener('keydown', this.boundKeyHandler);
    document.removeEventListener('pointerdown', this.boundPointerHandler, true);
    if (keepValue) this.renderPpsStatic();
  }

  async commitPps({ animateIfChanged = true } = {}) {
    if (!this.editing) return this.getPpsValue();
    const oldValue = this.getPpsValue();
    const next = this.setPpsValue(this.editBuffer || oldValue);
    const changed = Math.abs(next - oldValue) > 0.0001;
    this.endPpsEdit();
    if (!changed || !animateIfChanged) {
      this.renderPpsStatic();
      return next;
    }
    const token = ++this.bootToken;
    await this.typeInto(this.ppsValue, formatPps(next), token, 24);
    await this.animateCharge(next, token);
    return next;
  }

  cancelPpsEdit() {
    this.endPpsEdit({ keepValue: true });
  }

  handleGlobalPointerDown(event) {
    if (!this.editing) return;
    if (this.ppsLine?.contains(event.target)) return;
    this.commitPps({ animateIfChanged: true });
  }

  handleKeyDown(event) {
    if (!this.editing) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      this.commitPps({ animateIfChanged: true });
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      this.cancelPpsEdit();
      return;
    }
    if (event.key === 'Backspace') {
      event.preventDefault();
      this.editBuffer = this.editBuffer.slice(0, -1);
      this.ppsValue.textContent = this.editBuffer || '0';
      return;
    }
    if (event.key === 'Delete') {
      event.preventDefault();
      this.editBuffer = '';
      this.ppsValue.textContent = '0';
      return;
    }
    if (/^[0-9.]$/.test(event.key)) {
      event.preventDefault();
      if (event.key === '.' && this.editBuffer.includes('.')) return;
      if (this.editBuffer.length >= 5) return;
      this.editBuffer += event.key;
      this.ppsValue.textContent = this.editBuffer;
    }
  }

  async deploy(onStart) {
    if (!this.selected || this.selected.locked || this.startButton?.disabled) return;
    await this.commitPps({ animateIfChanged: false });
    this.startButton.classList.add('deploying');
    this.startButton.textContent = 'INITIATING...';
    await sleep(260);
    this.startButton.classList.remove('deploying');
    this.startButton.textContent = 'DEPLOY AI';
    onStart?.(this.selected);
  }
}
