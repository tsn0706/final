import { clampNumber } from './dom.js';

const DEFAULT_SEGMENTS = 10;

export function ppsSegments(value, segments = DEFAULT_SEGMENTS) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  // HEADTRIS PPS meter: 1.0 PPS starts at one cell; every +0.5 PPS adds one cell.
  // Values below 1.0 still show the minimum active cell, while high values saturate.
  const filled = Math.floor((Math.max(1.0, n) - 1.0) / 0.5) + 1;
  return Math.max(0, Math.min(segments, filled));
}

let activeTerminalControl = null;
let terminalControls = [];
let globalHandlersInstalled = false;

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function normalizeLabel(text) {
  return String(text || '')
    .replace(/\s+/g, ' ')
    .replace(/[:：]/g, '')
    .trim();
}

function allTerminalButtons() {
  return Array.from(document.querySelectorAll('.terminal-value-line'));
}

function syncEditingDomState() {
  terminalControls.forEach(control => {
    const isActive = activeTerminalControl === control && control.editing;
    control.button?.classList.toggle('editing', isActive);
    if (control.cursorEl) control.cursorEl.hidden = !isActive;
    if (!isActive) control.detachEditListeners();
    control.editing = isActive;
  });
  allTerminalButtons().forEach(button => {
    const owner = terminalControls.find(control => control.button === button);
    button.classList.toggle('editing', Boolean(owner && activeTerminalControl === owner && owner.editing));
  });
}

function clearAllEditors() {
  const active = activeTerminalControl;
  activeTerminalControl = null;
  terminalControls.forEach(control => {
    control.editing = false;
    control.detachEditListeners();
    if (control.cursorEl) control.cursorEl.hidden = true;
    control.button?.classList.remove('editing');
  });
  return active;
}

function installGlobalHandlers() {
  if (globalHandlersInstalled) return;
  globalHandlersInstalled = true;

  document.addEventListener('pointerdown', (event) => {
    const active = activeTerminalControl;
    if (!active || !active.editing) return;
    if (active.containsTarget(event.target)) return;
    active.commitNow({ animateIfChanged: true });
  }, true);
}

function activateTerminalControl(control) {
  if (!control) return;
  installGlobalHandlers();


  if (activeTerminalControl && activeTerminalControl !== control) {
    activeTerminalControl.commitNow({ animateIfChanged: true });
  }
  if (activeTerminalControl === control && control.editing) return;

  clearAllEditors();
  activeTerminalControl = control;
  control.beginEdit();
  syncEditingDomState();
}

export class TerminalNumberControl {
  constructor({ input, label, suffix = '', min = 0, max = 100, fallback = 0, decimals = 0, segmentMode = 'range', onCommit }) {
    this.input = input;
    this.label = normalizeLabel(label);
    this.suffix = suffix;
    this.min = Number(min);
    this.max = Number(max);
    this.fallback = fallback;
    this.decimals = decimals;
    this.segmentMode = segmentMode;
    this.onCommit = onCommit;

    this.editing = false;
    this.animating = false;
    this.originalValue = null;
    this.editBuffer = '';
    this.animationToken = 0;
    this.boundKeyHandler = null;
    this.boundPasteHandler = null;
    this.barCells = [];
  }

  mount(row) {
    if (!row || !this.input || row.dataset.terminalMounted === 'true') return;
    row.dataset.terminalMounted = 'true';
    row.classList.add('terminal-setting-row');
    this.input.classList.add('terminal-hidden-input');

    const oldLabel = row.querySelector('label');
    if (oldLabel) oldLabel.classList.add('terminal-source-label');

    const terminal = document.createElement('button');
    terminal.type = 'button';
    terminal.className = 'terminal-value-line';
    terminal.setAttribute('aria-label', `${this.label} setting. Double click to edit.`);
    terminal.innerHTML = `
      <span class="terminal-readout">
        <span class="terminal-label"></span>
        <span class="terminal-value"></span>
        <span class="terminal-cursor" aria-hidden="true">_</span>
      </span>
      <span class="terminal-charge" aria-hidden="true"></span>
    `;

    this.labelEl = terminal.querySelector('.terminal-label');
    this.valueEl = terminal.querySelector('.terminal-value');
    this.cursorEl = terminal.querySelector('.terminal-cursor');
    this.chargeEl = terminal.querySelector('.terminal-charge');
    this.labelEl.textContent = this.label;
    this.cursorEl.hidden = true;

    this.barCells = Array.from({ length: DEFAULT_SEGMENTS }, () => {
      const cell = document.createElement('i');
      this.chargeEl.appendChild(cell);
      return cell;
    });

    this.input.insertAdjacentElement('afterend', terminal);
    this.button = terminal;
    this.renderStatic();

    terminal.addEventListener('dblclick', (event) => {
      event.preventDefault();
      event.stopPropagation();
      activateTerminalControl(this);
    });
  }

  containsTarget(target) {
    return Boolean(target && (target === this.button || this.button?.contains(target)));
  }

  readValue() {
    return clampNumber(this.input.value, this.min, this.max, this.fallback);
  }

  normalizeValue(value) {
    const next = clampNumber(value, this.min, this.max, this.fallback);
    return this.decimals > 0 ? Number(next.toFixed(this.decimals)) : Math.round(next);
  }

  valueToInputText(value) {
    const number = this.normalizeValue(value);
    return this.decimals > 0 ? number.toFixed(this.decimals) : String(number);
  }

  formatValue(value) {
    return `${this.valueToInputText(value)}${this.suffix}`;
  }

  segmentsFor(value) {
    if (this.segmentMode === 'pps') return ppsSegments(value, DEFAULT_SEGMENTS);
    if (this.max <= this.min) return 0;
    const t = Math.max(0, Math.min(1, (Number(value) - this.min) / (this.max - this.min)));
    return Math.max(0, Math.min(DEFAULT_SEGMENTS, Math.round(t * DEFAULT_SEGMENTS)));
  }

  setBar(count) {
    this.barCells.forEach((cell, index) => cell.classList.toggle('filled', index < count));
  }

  renderStatic() {
    const value = this.readValue();
    this.valueEl.textContent = this.formatValue(value);
    this.setBar(this.segmentsFor(value));
  }

  beginEdit() {
    this.animationToken += 1;
    this.animating = false;
    this.button?.classList.remove('committing');

    this.editing = true;
    this.originalValue = this.normalizeValue(this.readValue());
    this.editBuffer = this.valueToInputText(this.originalValue);
    this.valueEl.textContent = this.editBuffer;
    this.setBar(0);
    this.cursorEl.hidden = false;

    this.boundKeyHandler = (event) => this.handleEditKey(event);
    this.boundPasteHandler = (event) => this.handleEditPaste(event);
    document.addEventListener('keydown', this.boundKeyHandler, true);
    document.addEventListener('paste', this.boundPasteHandler, true);
  }

  detachEditListeners() {
    if (this.boundKeyHandler) document.removeEventListener('keydown', this.boundKeyHandler, true);
    if (this.boundPasteHandler) document.removeEventListener('paste', this.boundPasteHandler, true);
    this.boundKeyHandler = null;
    this.boundPasteHandler = null;
  }

  handleEditKey(event) {
    if (!this.editing || activeTerminalControl !== this) return;
    const key = event.key;
    if (key === 'Enter') {
      event.preventDefault();
      event.stopPropagation();
      this.commitNow({ animateIfChanged: true });
      return;
    }
    if (key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      this.cancelEdit();
      return;
    }
    if (key === 'Backspace') {
      event.preventDefault();
      event.stopPropagation();
      this.editBuffer = this.editBuffer.slice(0, -1);
      this.updateEditText();
      return;
    }
    if (key === 'Delete') {
      event.preventDefault();
      event.stopPropagation();
      this.editBuffer = '';
      this.updateEditText();
      return;
    }
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (/^\d$/.test(key)) {
      event.preventDefault();
      event.stopPropagation();
      this.editBuffer += key;
      this.updateEditText();
      return;
    }
    if (this.decimals > 0 && key === '.' && !this.editBuffer.includes('.')) {
      event.preventDefault();
      event.stopPropagation();
      this.editBuffer = this.editBuffer || '0';
      this.editBuffer += '.';
      this.updateEditText();
    }
  }

  handleEditPaste(event) {
    if (!this.editing || activeTerminalControl !== this) return;
    const text = event.clipboardData?.getData('text') || '';
    if (!text) return;
    event.preventDefault();
    event.stopPropagation();

    const cleaned = this.decimals > 0
      ? text.replace(/[^0-9.]/g, '').replace(/(\..*)\./g, '$1')
      : text.replace(/\D/g, '');
    this.editBuffer += cleaned;
    this.updateEditText();
  }

  updateEditText() {
    this.valueEl.textContent = this.editBuffer;
  }

  commitNow({ animateIfChanged = true } = {}) {
    if (!this.editing) return false;

    const next = this.normalizeValue(this.editBuffer || this.input.value);
    const changed = next !== this.originalValue;
    this.input.value = this.valueToInputText(next);

    this.editing = false;
    this.detachEditListeners();
    this.cursorEl.hidden = true;
    if (activeTerminalControl === this) activeTerminalControl = null;
    syncEditingDomState();

    if (changed) {
      if (typeof this.onCommit === 'function') this.onCommit(next);
      if (animateIfChanged) this.commitAnimation(next);
      else this.renderStatic();
    } else {
      this.renderStatic();
    }
    return changed;
  }

  finishEdit(options = {}) {
    return Promise.resolve(this.commitNow(options));
  }

  cancelEdit() {
    if (!this.editing) return;
    this.editing = false;
    this.detachEditListeners();
    this.cursorEl.hidden = true;
    if (activeTerminalControl === this) activeTerminalControl = null;
    syncEditingDomState();
    this.renderStatic();
  }

  async commitAnimation(value) {
    const token = ++this.animationToken;
    this.animating = true;
    this.button.classList.add('committing');
    this.valueEl.textContent = '';
    this.setBar(0);
    await sleep(80);
    if (token !== this.animationToken) return;

    const valueString = this.formatValue(value);
    for (let i = 1; i <= valueString.length; i += 1) {
      if (token !== this.animationToken) return;
      this.valueEl.textContent = valueString.slice(0, i);
      await sleep(34);
    }
    const segments = this.segmentsFor(value);
    for (let i = 1; i <= segments; i += 1) {
      if (token !== this.animationToken) return;
      this.setBar(i);
      await sleep(36);
    }
    if (token !== this.animationToken) return;
    this.button.classList.remove('committing');
    this.animating = false;
  }

  async playBootSequence(delay = 0) {
    if (this.editing) return;
    const token = ++this.animationToken;
    const value = this.readValue();
    const labelString = this.label;
    const valueString = this.formatValue(value);

    this.animating = true;
    this.button?.classList.add('booting');
    this.button?.classList.remove('committing');
    this.labelEl.textContent = '';
    this.valueEl.textContent = '';
    this.cursorEl.hidden = true;
    this.setBar(0);

    if (delay > 0) await sleep(delay);
    if (token !== this.animationToken) return;

    this.button?.classList.add('boot-texting');
    for (let i = 1; i <= labelString.length; i += 1) {
      if (token !== this.animationToken) return;
      this.labelEl.textContent = labelString.slice(0, i);
      await sleep(18);
    }

    await sleep(28);
    if (token !== this.animationToken) return;

    for (let i = 1; i <= valueString.length; i += 1) {
      if (token !== this.animationToken) return;
      this.valueEl.textContent = valueString.slice(0, i);
      await sleep(26);
    }
    this.button?.classList.remove('boot-texting');

    await sleep(46);
    if (token !== this.animationToken) return;

    this.setBar(0);
    await sleep(35);
    const segments = this.segmentsFor(value);
    for (let i = 1; i <= segments; i += 1) {
      if (token !== this.animationToken) return;
      this.setBar(i);
      await sleep(30);
    }
    if (token !== this.animationToken) return;

    this.labelEl.textContent = labelString;
    this.valueEl.textContent = valueString;
    this.button?.classList.remove('booting', 'boot-texting');
    this.animating = false;
  }

  playBootCharge(delay = 0) {
    return this.playBootSequence(delay);
  }

  refresh() {
    if (!this.editing && !this.animating) this.renderStatic();
  }
}

export class SettingsTerminal {
  constructor({ onCommit } = {}) {
    this.onCommit = onCommit;
    this.controls = [];
  }

  mount(definitions) {
    this.controls = definitions.map(def => {
      const input = document.getElementById(def.id);
      if (!input) return null;
      const row = input.closest('.setting-row');
      const sourceLabel = row?.querySelector('label')?.textContent || def.label;
      const control = new TerminalNumberControl({
        input,
        label: def.label || sourceLabel,
        suffix: def.suffix || '',
        min: Number(input.min || def.min || 0),
        max: Number(input.max || def.max || 100),
        fallback: def.fallback ?? Number(input.value || 0),
        decimals: def.decimals || 0,
        segmentMode: def.segmentMode || 'range',
        onCommit: this.onCommit,
      });
      control.mount(row);
      return control;
    }).filter(Boolean);

    terminalControls = this.controls;
    syncEditingDomState();
  }

  commitActive() {
    if (!activeTerminalControl || !this.controls.includes(activeTerminalControl)) return Promise.resolve(false);
    return activeTerminalControl.finishEdit({ animateIfChanged: true });
  }

  cancelActive() {
    if (!activeTerminalControl || !this.controls.includes(activeTerminalControl)) return Promise.resolve(false);
    activeTerminalControl.cancelEdit();
    return Promise.resolve(true);
  }

  replayBootCharge(baseDelay = 0, stepDelay = 90) {
    this.controls.forEach((control, index) => {
      control.playBootSequence(baseDelay + index * stepDelay);
    });
  }

  refresh() {
    this.controls.forEach(control => control.refresh());
  }
}
