export const DEFAULT_KEYS = {
  left: 'ArrowLeft',
  right: 'ArrowRight',
  soft: 'ArrowDown',
  hard: 'Space',
  cw: 'ArrowUp',
  ccw: 'KeyZ',
  rot180: 'KeyA',
  hold: 'ShiftLeft',
  nextRound: 'KeyR',
  aiToggle: 'KeyP',
  menu: 'Escape',
};

export const SDF_PRESETS = {
  slow: 5,
  medium: 35,
  fast: 70,
  extreme: 100,
  instant: Infinity,
};

export const DEFAULT_HANDLING = {
  dasMs: 167,
  arrMs: 33,
  sdfMode: 'slow',
  sdf: SDF_PRESETS.slow,
  gravityMs: 800,
  lockDelayMs: 500,
  aiPps: 1.5,
  shadowEnabled: true,
  autoStart: false,
};

export const DEFAULT_GRAPHICS = {
  effectsQuality: 'high',
  backgroundBlocks: true,
  backgroundDensity: 75,
  backgroundCollision: false,
  backgroundMouseInteraction: true,
  trails: true,
  glowEffects: true,
  screenShake: true,
  garbageAnimations: true,
  gameplayScale: 100,
  showFPS: false,
  showPerformanceOverlay: false,
  showEntityCounter: false,
  attackProfiling: false,
};

const LEGACY_HANDLING_KEYS = ['ai_pps', 'gravity_ms', 'lock_delay_ms', 'das_ms', 'arr_ms', 'sdf'];

const LABELS = {
  left: 'Move Left:',
  right: 'Move Right:',
  soft: 'Soft Drop:',
  hard: 'Hard Drop:',
  ccw: 'Rotate Left:',
  cw: 'Rotate Right:',
  rot180: 'Rotate 180:',
  hold: 'Hold:',
  nextRound: 'Next Round:',
  aiToggle: 'AI Toggle:',
  menu: 'Menu:',
};

export class Settings {
  constructor() {
    this.keys = { ...DEFAULT_KEYS, ...safeJson(localStorage.getItem('tetrio_keys'), {}) };
    const h = safeJson(localStorage.getItem('tetrio_handling'), {});
    this.dasMs = Number(h.dasMs ?? localStorage.getItem('das_ms') ?? DEFAULT_HANDLING.dasMs);
    this.arrMs = Number(h.arrMs ?? localStorage.getItem('arr_ms') ?? DEFAULT_HANDLING.arrMs);
    this.sdfMode = h.sdfMode ?? inferSdfMode(Number(h.sdf ?? localStorage.getItem('sdf') ?? DEFAULT_HANDLING.sdf));
    this.sdf = Number(SDF_PRESETS[this.sdfMode] ?? h.sdf ?? localStorage.getItem('sdf') ?? DEFAULT_HANDLING.sdf);
    this.aiPps = clampPps(Number(h.aiPps ?? localStorage.getItem('ai_pps') ?? DEFAULT_HANDLING.aiPps));
    // v39.6: lock delay is no longer user-facing; keep it system-fixed.
    this.lockDelayMs = DEFAULT_HANDLING.lockDelayMs;
    this.gravityMs = Number(h.gravityMs ?? localStorage.getItem('gravity_ms') ?? DEFAULT_HANDLING.gravityMs);
    this.shadowEnabled = Boolean(h.shadowEnabled ?? DEFAULT_HANDLING.shadowEnabled);
    this.autoStart = Boolean(h.autoStart ?? DEFAULT_HANDLING.autoStart);
    this.graphics = this.loadGraphics();
    this.migrateLegacyStorage();
  }

  migrateLegacyStorage() {
    // v37: keep reading old one-value keys for compatibility, but consolidate future writes
    // into tetrio_handling / tetrio_keys so settings do not keep spreading across storage.
    if (!localStorage.getItem('tetrio_handling')) this.save();
    for (const key of LEGACY_HANDLING_KEYS) localStorage.removeItem(key);
  }

  loadGraphics() {
    const stored = safeJson(localStorage.getItem('tetrio_graphics'), {});
    return normalizeGraphics({ ...DEFAULT_GRAPHICS, ...stored });
  }

  saveGraphics() {
    this.graphics = normalizeGraphics(this.graphics);
    localStorage.setItem('tetrio_graphics', JSON.stringify(this.graphics));
    window.dispatchEvent(new CustomEvent('headtris:graphicsChanged', { detail: { graphics: this.graphics } }));
  }

  save() {
    localStorage.setItem('tetrio_keys', JSON.stringify(this.keys));
    localStorage.setItem('tetrio_handling', JSON.stringify({
      dasMs: this.dasMs,
      arrMs: this.arrMs,
      sdfMode: this.sdfMode,
      sdf: this.sdfMode === 'instant' ? 'Infinity' : this.sdf,
      gravityMs: this.gravityMs,
      lockDelayMs: this.lockDelayMs,
      aiPps: this.aiPps,
      shadowEnabled: this.shadowEnabled,
      autoStart: this.autoStart,
    }));
    this.saveGraphics();
  }

  reset() {
    this.keys = { ...DEFAULT_KEYS };
    Object.assign(this, DEFAULT_HANDLING);
    this.graphics = normalizeGraphics({ ...DEFAULT_GRAPHICS });
    this.save();
  }

  renderKeybinds(container, options = {}) {
    const draftKeys = options.draftKeys || this.keys;
    const onChange = typeof options.onChange === 'function' ? options.onChange : null;
    container.innerHTML = '';
    const buttons = [];

    const refreshDuplicateState = () => {
      const duplicates = Settings.findDuplicateKeys(draftKeys);
      for (const button of buttons) {
        const action = button.dataset.action;
        const duplicate = duplicates.actions.has(action);
        button.classList.toggle('duplicate', duplicate);
        button.title = duplicate ? 'Duplicate key binding' : '';
      }
    };

    for (const action of Object.keys(DEFAULT_KEYS)) {
      const label = document.createElement('div');
      label.textContent = LABELS[action] || `${action}:`;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'key-button';
      btn.dataset.action = action;
      btn.textContent = prettyKey(draftKeys[action]);
      buttons.push(btn);
      btn.addEventListener('click', () => {
        btn.classList.add('listening');
        btn.textContent = 'PRESS KEY...';
        const listener = (e) => {
          e.preventDefault();
          e.stopPropagation();
          draftKeys[action] = e.code;
          btn.textContent = prettyKey(e.code);
          btn.classList.remove('listening');
          window.removeEventListener('keydown', listener, true);
          refreshDuplicateState();
          onChange?.(draftKeys);
        };
        window.addEventListener('keydown', listener, true);
      });
      const zero = document.createElement('div');
      zero.className = 'aux-zero';
      zero.textContent = '0';
      container.append(label, btn, zero);
    }
    refreshDuplicateState();
  }

  static findDuplicateKeys(keys) {
    const seen = new Map();
    const actions = new Set();
    const codes = new Set();
    for (const [action, code] of Object.entries(keys || {})) {
      if (!code) continue;
      if (seen.has(code)) {
        actions.add(action);
        actions.add(seen.get(code));
        codes.add(code);
      } else {
        seen.set(code, action);
      }
    }
    return { actions, codes, hasDuplicates: actions.size > 0 };
  }
}

function inferSdfMode(sdf) {
  if (sdf === Infinity || String(sdf) === 'Infinity') return 'instant';
  let best = 'instant';
  let bestDelta = Infinity;
  for (const [mode, value] of Object.entries(SDF_PRESETS)) {
    if (value === Infinity) continue;
    const delta = Math.abs(Number(sdf) - value);
    if (delta < bestDelta) { best = mode; bestDelta = delta; }
  }
  return best;
}

function safeJson(text, fallback) {
  try { return JSON.parse(text || ''); } catch { return fallback; }
}

function clampPps(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_HANDLING.aiPps;
  return Math.max(0.8, Math.min(8, n));
}

export function prettyKey(code) {
  const map = {
    Space: 'space',
    ArrowLeft: 'Left',
    ArrowRight: 'Right',
    ArrowUp: 'Up',
    ArrowDown: 'Down',
    ShiftLeft: 'Left Shift',
    ShiftRight: 'Right Shift',
    ControlLeft: 'Left Ctrl',
    ControlRight: 'Right Ctrl',
    AltLeft: 'Left Alt',
    AltRight: 'Right Alt',
    Enter: 'Enter',
    Tab: 'Tab',
    Escape: 'Esc',
  };
  if (map[code]) return map[code];
  return code.replace('Key', '').replace('Digit', '').replace('Numpad', 'Num ');
}


export function normalizeGraphics(input = {}) {
  const g = { ...DEFAULT_GRAPHICS, ...input };
  // v54.7: Graphics preset was replaced by Effects Quality. Keep reading old
  // attackEffects/graphicsPreset values once so existing localStorage migrates cleanly.
  if (!['ultra','high','medium','low','off'].includes(g.effectsQuality)) {
    if (['ultra','high','medium','low','off'].includes(g.attackEffects)) g.effectsQuality = g.attackEffects;
    else if (['ultra','high','medium','low'].includes(g.graphicsPreset)) g.effectsQuality = g.graphicsPreset;
    else g.effectsQuality = DEFAULT_GRAPHICS.effectsQuality;
  }
  delete g.graphicsPreset;
  delete g.attackEffects;
  g.backgroundDensity = [25, 50, 75, 100].includes(Number(g.backgroundDensity)) ? Number(g.backgroundDensity) : 75;
  g.gameplayScale = clampGameplayScale(g.gameplayScale);
  for (const key of ['backgroundBlocks','backgroundCollision','backgroundMouseInteraction','trails','glowEffects','screenShake','garbageAnimations']) {
    g[key] = Boolean(g[key]);
  }
  // Developer overlays are no longer user-facing Settings options. System Monitor
  // now owns these diagnostics, so keep legacy overlay flags disabled even if an
  // older localStorage value had them enabled.
  for (const key of ['showFPS','showPerformanceOverlay','showEntityCounter','attackProfiling']) {
    g[key] = false;
  }
  return g;
}

function clampGameplayScale(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return DEFAULT_GRAPHICS.gameplayScale;
  return Math.max(30, Math.min(100, Math.round(n)));
}
