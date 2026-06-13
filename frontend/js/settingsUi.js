import { $, clampNumber } from './dom.js';
import { SDF_PRESETS, Settings, DEFAULT_KEYS, DEFAULT_HANDLING, DEFAULT_GRAPHICS, normalizeGraphics } from './settings.js';
import { SettingsTerminal } from './settingsTerminal.js';

const GRAPHICS_BOOL_KEYS = [
  'backgroundBlocks', 'backgroundCollision', 'backgroundMouseInteraction', 'trails',
  'glowEffects', 'screenShake', 'garbageAnimations',
];

export class SettingsPanel {
  constructor({ settings, player, ai, bot, renderer, log }) {
    this.settings = settings;
    this.player = player;
    this.ai = ai;
    this.bot = bot;
    this.renderer = renderer;
    this.log = log;
    this.terminal = new SettingsTerminal({ onCommit: () => this.syncDraftFromInputs({ skipTerminalRefresh: true }) });
    this.keyDraft = { ...this.settings.keys };
    this.handlingDraft = this.createHandlingDraftFromSettings();
    this.graphicsDraft = normalizeGraphics({ ...(this.settings.graphics || DEFAULT_GRAPHICS) });
    this.graphicsIds = {
      effectsQuality: 'effects-quality', backgroundDensity: 'background-density',
      gameplayScale: 'gameplay-scale',
      backgroundBlocks: 'graphics-background-blocks', backgroundCollision: 'graphics-background-collision', backgroundMouseInteraction: 'graphics-background-mouse-interaction', trails: 'graphics-trails', glowEffects: 'graphics-glow',
      screenShake: 'graphics-screen-shake', garbageAnimations: 'graphics-garbage-animations',
    };
  }

  init() {
    this.startDraftFromSaved();
    this.writeDraftToInputs();

    this.terminal.mount([
      { id: 'das-ms', label: 'DAS', suffix: 'ms', fallback: DEFAULT_HANDLING.dasMs },
      { id: 'arr-ms', label: 'ARR', suffix: 'ms', fallback: DEFAULT_HANDLING.arrMs },
      { id: 'ai-pps-input', label: 'AI PPS', suffix: '', min: 0.8, max: 8, fallback: DEFAULT_HANDLING.aiPps, decimals: 1, segmentMode: 'pps' },
      { id: 'gravity-ms', label: 'GRAVITY', suffix: 'ms', fallback: DEFAULT_HANDLING.gravityMs },
    ]);

    for (const id of ['das-ms', 'arr-ms', 'ai-pps-input', 'gravity-ms']) {
      $(id).addEventListener('change', () => this.syncDraftFromInputs());
      $(id).addEventListener('input', () => this.syncDraftFromInputs({ skipTerminalRefresh: true }));
    }

    document.querySelectorAll('input[name="sdf-mode"]').forEach(input => {
      input.addEventListener('change', () => this.syncDraftFromInputs());
    });
    $('shadow-enabled').addEventListener('change', () => this.syncDraftFromInputs());
    $('auto-start-enabled').addEventListener('change', () => this.syncDraftFromInputs());
    this.bindGraphicsInputs();

    $('btn-save-settings').addEventListener('click', async () => {
      await this.terminal.commitActive();
      this.syncDraftFromInputs({ skipTerminalRefresh: true });
      this.syncGraphicsDraftFromInputs();
      if (!this.validateKeyDraft({ shake: true })) return;
      this.applyDraftsToSettings();
      this.settings.save();
      this.applySavedSettingsToRuntime({ notify: true, source: 'settings-save' });
      this.markDirty(false);
      this.flashSaved();
      $('settings-dialog').close();
    });

    $('btn-reset-settings').addEventListener('click', async () => {
      await this.terminal.commitActive();
      this.resetDraftsToDefaults();
      this.writeDraftToInputs();
      this.terminal.refresh();
      this.markDirty(true);
      this.log?.('Draft settings reset. Press SAVE CONFIG to apply.');
      this.runOpenSequence();
    });

    $('btn-close-settings').addEventListener('click', async () => {
      // X means discard all unsaved edits. Do not commit the current draft to saved settings.
      await this.terminal.cancelActive?.();
      this.startDraftFromSaved();
      this.writeDraftToInputs();
      this.markDirty(false);
      $('settings-dialog').close();
    });

    $('settings-dialog').addEventListener('cancel', async (event) => {
      event.preventDefault();
      await this.terminal.cancelActive?.();
      this.startDraftFromSaved();
      this.writeDraftToInputs();
      this.markDirty(false);
      $('settings-dialog').close();
    });

    document.querySelectorAll('.tab').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.tab-page').forEach(page => page.classList.toggle('active', page.dataset.page === btn.dataset.tab));
        this.runOpenSequence();
      });
    });

    this.bindPageDragScroll();
    this.markDirty(false);
  }

  createHandlingDraftFromSettings() {
    return {
      dasMs: this.settings.dasMs,
      arrMs: this.settings.arrMs,
      sdfMode: this.settings.sdfMode,
      sdf: this.settings.sdf,
      gravityMs: this.settings.gravityMs,
      lockDelayMs: this.settings.lockDelayMs,
      aiPps: this.settings.aiPps,
      shadowEnabled: this.settings.shadowEnabled,
      autoStart: this.settings.autoStart,
    };
  }

  startDraftFromSaved() {
    this.keyDraft = { ...this.settings.keys };
    this.handlingDraft = this.createHandlingDraftFromSettings();
    this.graphicsDraft = normalizeGraphics({ ...(this.settings.graphics || DEFAULT_GRAPHICS) });
    this.refreshKeybindDraft();
  }

  resetDraftsToDefaults() {
    this.keyDraft = { ...DEFAULT_KEYS };
    this.handlingDraft = {
      dasMs: DEFAULT_HANDLING.dasMs,
      arrMs: DEFAULT_HANDLING.arrMs,
      sdfMode: DEFAULT_HANDLING.sdfMode,
      sdf: DEFAULT_HANDLING.sdf,
      gravityMs: DEFAULT_HANDLING.gravityMs,
      lockDelayMs: DEFAULT_HANDLING.lockDelayMs,
      aiPps: DEFAULT_HANDLING.aiPps,
      shadowEnabled: DEFAULT_HANDLING.shadowEnabled,
      autoStart: DEFAULT_HANDLING.autoStart,
    };
    this.graphicsDraft = normalizeGraphics({ ...DEFAULT_GRAPHICS });
    this.refreshKeybindDraft();
  }

  writeDraftToInputs() {
    $('das-ms').value = this.handlingDraft.dasMs;
    $('arr-ms').value = this.handlingDraft.arrMs;
    $('gravity-ms').value = this.handlingDraft.gravityMs;
    $('ai-pps-input').value = this.handlingDraft.aiPps;
    $('ai-pps-value').textContent = Number(this.handlingDraft.aiPps).toFixed(1);
    $('shadow-enabled').checked = !!this.handlingDraft.shadowEnabled;
    $('auto-start-enabled').checked = !!this.handlingDraft.autoStart;
    const sdfRadio = document.querySelector(`input[name="sdf-mode"][value="${this.handlingDraft.sdfMode}"]`)
      || document.querySelector('input[name="sdf-mode"][value="instant"]');
    if (sdfRadio) sdfRadio.checked = true;
    this.writeGraphicsDraftToInputs();
    this.terminal.refresh();
    this.markDirty(this.hasUnsavedChanges());
  }

  refreshKeybindDraft() {
    this.settings.renderKeybinds($('keybinds'), {
      draftKeys: this.keyDraft,
      onChange: () => {
        this.validateKeyDraft({ shake: false });
        this.markDirty(this.hasUnsavedChanges());
      },
    });
    this.validateKeyDraft({ shake: false });
  }

  validateKeyDraft(options = {}) {
    const result = Settings.findDuplicateKeys(this.keyDraft);
    const dialog = $('settings-dialog');
    dialog?.classList.toggle('settings-invalid-keys', result.hasDuplicates);
    if (result.hasDuplicates && options.shake) {
      dialog?.classList.remove('settings-key-shake');
      void dialog?.offsetWidth;
      dialog?.classList.add('settings-key-shake');
      this.log?.('Keybind conflict: two actions cannot use the same key.');
    }
    return !result.hasDuplicates;
  }

  readHandlingDraftFromInputs() {
    const selectedSdf = document.querySelector('input[name="sdf-mode"]:checked');
    const sdfMode = selectedSdf ? selectedSdf.value : 'instant';
    return {
      dasMs: clampNumber($('das-ms').value, 0, 500, DEFAULT_HANDLING.dasMs),
      arrMs: clampNumber($('arr-ms').value, 0, 200, DEFAULT_HANDLING.arrMs),
      sdfMode,
      sdf: SDF_PRESETS[sdfMode] ?? SDF_PRESETS.instant,
      gravityMs: clampNumber($('gravity-ms').value, 50, 2000, DEFAULT_HANDLING.gravityMs),
      lockDelayMs: DEFAULT_HANDLING.lockDelayMs,
      aiPps: clampNumber($('ai-pps-input').value, 0.8, 8, DEFAULT_HANDLING.aiPps),
      shadowEnabled: $('shadow-enabled').checked,
      autoStart: $('auto-start-enabled').checked,
    };
  }

  syncDraftFromInputs(options = {}) {
    this.handlingDraft = this.readHandlingDraftFromInputs();
    $('das-ms').value = this.handlingDraft.dasMs;
    $('arr-ms').value = this.handlingDraft.arrMs;
    $('gravity-ms').value = this.handlingDraft.gravityMs;
    $('ai-pps-input').value = this.handlingDraft.aiPps;
    $('ai-pps-value').textContent = Number(this.handlingDraft.aiPps).toFixed(1);
    this.markDirty(this.hasUnsavedChanges());
    if (!options.skipTerminalRefresh) this.terminal.refresh();
  }

  writeGraphicsDraftToInputs() {
    const g = this.graphicsDraft || {};
    const setValue = (key, value) => {
      const el = $(this.graphicsIds[key]);
      if (el) el.value = String(value);
      const radio = document.querySelector(`input[name="${this.graphicsIds[key]}-choice"][value="${value}"]`);
      if (radio) radio.checked = true;
    };
    const setChecked = (key, value) => { const el = $(this.graphicsIds[key]); if (el) el.checked = !!value; };
    setValue('effectsQuality', g.effectsQuality);
    setValue('backgroundDensity', g.backgroundDensity);
    const scale = clampNumber(g.gameplayScale, 30, 100, DEFAULT_GRAPHICS.gameplayScale);
    const scaleInput = $(this.graphicsIds.gameplayScale);
    if (scaleInput) {
      scaleInput.value = String(scale);
      this.updateGameplayScaleSliderFill(scaleInput, scale);
    }
    const scaleValue = $('gameplay-scale-value');
    if (scaleValue) scaleValue.textContent = `${scale}%`;
    for (const key of GRAPHICS_BOOL_KEYS) setChecked(key, g[key]);
  }

  updateGameplayScaleSliderFill(input, value = input?.value) {
    if (!input) return;
    const min = Number(input.min || 30);
    const max = Number(input.max || 100);
    const n = clampNumber(value, min, max, DEFAULT_GRAPHICS.gameplayScale);
    const pct = ((n - min) / Math.max(1, max - min)) * 100;
    input.style.setProperty('--scale-fill', `${pct}%`);
    input.parentElement?.style.setProperty('--scale-fill', `${pct}%`);
  }

  bindGraphicsInputs() {
    document.querySelectorAll('.graphics-segment-group input[type="radio"]').forEach(input => {
      input.addEventListener('change', () => this.syncGraphicsDraftFromInputs());
    });
    const scaleInput = $(this.graphicsIds.gameplayScale);
    if (scaleInput) {
      scaleInput.addEventListener('input', () => this.syncGraphicsDraftFromInputs());
      scaleInput.addEventListener('change', () => this.syncGraphicsDraftFromInputs());
    }
    for (const key of GRAPHICS_BOOL_KEYS) {
      const el = $(this.graphicsIds[key]);
      if (el) el.addEventListener('change', () => this.syncGraphicsDraftFromInputs());
    }
  }

  syncGraphicsDraftFromInputs() {
    const hiddenValue = (key, fallback) => $(this.graphicsIds[key])?.value ?? fallback;
    const checked = (key) => !!$(this.graphicsIds[key])?.checked;
    document.querySelectorAll('.graphics-segment-group').forEach(group => {
      const hidden = $(group.dataset.hiddenInput);
      const selected = group.querySelector('input[type="radio"]:checked');
      if (hidden && selected) hidden.value = selected.value;
    });
    this.graphicsDraft = normalizeGraphics({
      ...this.graphicsDraft,
      effectsQuality: hiddenValue('effectsQuality', this.graphicsDraft.effectsQuality),
      backgroundDensity: Number(hiddenValue('backgroundDensity', this.graphicsDraft.backgroundDensity)),
      gameplayScale: clampNumber($(this.graphicsIds.gameplayScale)?.value, 30, 100, DEFAULT_GRAPHICS.gameplayScale),
      ...Object.fromEntries(GRAPHICS_BOOL_KEYS.map(key => [key, checked(key)])),
    });
    this.writeGraphicsDraftToInputs();
    this.markDirty(this.hasUnsavedChanges());
  }

  bindPageDragScroll() {
    document.querySelectorAll('#settings-dialog .tab-page').forEach(page => {
      let dragging = false;
      let startY = 0;
      let startScrollTop = 0;
      let pointerId = null;

      page.addEventListener('pointerdown', (event) => {
        if (event.button !== 0) return;
        if (event.target.closest('button, input, label, .terminal-value-line, .terminal-segment-group, .terminal-toggle')) return;
        dragging = true;
        pointerId = event.pointerId;
        startY = event.clientY;
        startScrollTop = page.scrollTop;
        page.classList.add('drag-scrolling');
        page.setPointerCapture?.(pointerId);
      });

      page.addEventListener('pointermove', (event) => {
        if (!dragging) return;
        const dy = event.clientY - startY;
        page.scrollTop = startScrollTop - dy;
        if (Math.abs(dy) > 3) event.preventDefault();
      });

      const endDrag = () => {
        if (!dragging) return;
        dragging = false;
        page.classList.remove('drag-scrolling');
        pointerId = null;
      };

      page.addEventListener('pointerup', endDrag);
      page.addEventListener('pointercancel', endDrag);
      page.addEventListener('lostpointercapture', endDrag);
    });
  }

  applyDraftsToSettings() {
    this.settings.keys = { ...this.keyDraft };
    this.settings.dasMs = this.handlingDraft.dasMs;
    this.settings.arrMs = this.handlingDraft.arrMs;
    this.settings.sdfMode = this.handlingDraft.sdfMode;
    this.settings.sdf = this.handlingDraft.sdf;
    this.settings.gravityMs = this.handlingDraft.gravityMs;
    this.settings.lockDelayMs = DEFAULT_HANDLING.lockDelayMs;
    this.settings.aiPps = this.handlingDraft.aiPps;
    this.settings.shadowEnabled = this.handlingDraft.shadowEnabled;
    this.settings.autoStart = this.handlingDraft.autoStart;
    this.settings.graphics = normalizeGraphics({ ...this.graphicsDraft });
  }

  applySavedSettingsToRuntime({ notify = false, source = 'settings' } = {}) {
    this.player.lockDelayMs = this.settings.lockDelayMs;
    this.ai.lockDelayMs = this.settings.lockDelayMs;
    this.bot.pps = this.settings.aiPps;
    this.renderer.shadowEnabled = this.settings.shadowEnabled;
    if (notify) {
      window.dispatchEvent(new CustomEvent('headtris:aiPpsChanged', { detail: { value: this.settings.aiPps, source } }));
      window.dispatchEvent(new CustomEvent('headtris:graphicsChanged', { detail: { graphics: this.settings.graphics } }));
    }
  }

  hasUnsavedChanges() {
    const h = this.handlingDraft;
    const keyChanged = JSON.stringify(this.keyDraft) !== JSON.stringify(this.settings.keys);
    const handlingChanged = h.dasMs !== this.settings.dasMs
      || h.arrMs !== this.settings.arrMs
      || h.sdfMode !== this.settings.sdfMode
      || h.gravityMs !== this.settings.gravityMs
      || Number(h.aiPps) !== Number(this.settings.aiPps)
      || Boolean(h.shadowEnabled) !== Boolean(this.settings.shadowEnabled)
      || Boolean(h.autoStart) !== Boolean(this.settings.autoStart);
    const graphicsChanged = JSON.stringify(normalizeGraphics(this.graphicsDraft)) !== JSON.stringify(normalizeGraphics(this.settings.graphics));
    return keyChanged || handlingChanged || graphicsChanged;
  }

  markDirty(isDirty) {
    const dialog = $('settings-dialog');
    dialog?.classList.toggle('settings-dirty', Boolean(isDirty));
    const saveBtn = $('btn-save-settings');
    if (saveBtn) saveBtn.classList.toggle('settings-save-dirty', Boolean(isDirty));
  }

  flashSaved() {
    const btn = $('btn-save-settings');
    if (!btn) return;
    const old = btn.textContent;
    btn.textContent = 'CONFIG SAVED';
    btn.classList.add('settings-save-flash');
    setTimeout(() => {
      btn.textContent = old;
      btn.classList.remove('settings-save-flash');
    }, 650);
  }

  runOpenSequence() {
    const dialog = $('settings-dialog');
    const activePage = dialog.querySelector('.tab-page.active');
    if (!activePage) return;

    const items = [
      ...dialog.querySelectorAll('.tabbar .tab, .tabbar .close-btn'),
      ...activePage.querySelectorAll('h2, p:not(.hint), .keybinds > *, .setting-row, .hint'),
      ...dialog.querySelectorAll('.dialog-actions button'),
    ];

    items.forEach((item) => {
      item.classList.remove('settings-seq-in');
      item.classList.add('settings-seq-item');
      item.style.removeProperty('--seq-delay');
    });

    requestAnimationFrame(() => {
      items.forEach((item, index) => {
        item.style.setProperty('--seq-delay', `${Math.min(index * 58, 620)}ms`);
        item.classList.add('settings-seq-in');
      });
      if (activePage.dataset.page === 'game') this.terminal.replayBootCharge(180, 92);
    });
  }

  open() {
    this.startDraftFromSaved();
    this.writeDraftToInputs();
    if (!$('settings-dialog').open) $('settings-dialog').showModal();
    this.runOpenSequence();
  }
}
