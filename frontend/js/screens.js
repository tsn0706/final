import { $ } from './dom.js';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const LOADING_TIMING = Object.freeze({
  startDelay: 120,
  stepDelay: 300,
  tCoreStep: 300,
  finalDelay: 420,
});


export class ScreenController {
  constructor({ getInLobby, getLoadingActive, getPaused, setFlags }) {
    this.getInLobby = getInLobby;
    this.getLoadingActive = getLoadingActive;
    this.getPaused = getPaused;
    this.setFlags = setFlags;
    this.loadingTTimer = null;
    this.loadingTAngle = 0;
    this.loadingTStepMs = LOADING_TIMING.tCoreStep;
  }

  setPaused(value) {
    if (this.getInLobby() || this.getLoadingActive()) return;
    this.setFlags({ paused: value });
    $('pause-overlay').classList.toggle('hidden', !value);
  }

  togglePause() {
    if (this.getInLobby() || this.getLoadingActive()) return;
    const overlayOpen = !$('pause-overlay').classList.contains('hidden');
    this.setPaused(!overlayOpen);
  }

  currentPaused() {
    return !$('pause-overlay').classList.contains('hidden');
  }

  showLobby() {
    this.setFlags({ inLobby: true, paused: true, loadingActive: false });
    $('loading-screen').classList.add('hidden');
    $('pause-overlay').classList.add('hidden');
    $('lobby-screen').classList.remove('hidden');
  }

  runBootSequence(done) {
    this.setFlags({ inLobby: false, paused: true, loadingActive: true });
    $('lobby-screen').classList.add('hidden');
    $('pause-overlay').classList.add('hidden');
    this.runLoadingSequence(() => {
      done?.();
    }, {
      steps: [
        ['BOOTING HEADTRIS CORE', 'CHECKING TERMINAL UI', 18],
        ['SYNCING AI ARENA', 'LOADING PROFILE MODULES', 42],
        ['CALIBRATING FIELD', 'PREPARING BACKGROUND SYSTEM', 68],
        ['READY', 'ENTERING AI ARENA', 100],
      ],
    });
  }

  async runLoadingSequence(done, options = {}) {
    this.setFlags({ inLobby: false, paused: true, loadingActive: true });
    $('lobby-screen').classList.add('hidden');
    $('pause-overlay').classList.add('hidden');
    const screen = $('loading-screen');
    const fill = $('loading-bar-fill');
    const text = $('loading-text');
    const sub = $('loading-sub');
    const bar = $('loading-bar');
    const steps = options.steps || [
      ['DEPLOYING AI CORE', 'CONNECTING SELECTED CONTROLLER', 18],
      ['INITIALIZING PLAYFIELD', '40×10 MATRIX READY', 40],
      ['SYNCHRONIZING GARBAGE SYSTEM', 'ATTACK TABLE ONLINE', 64],
      ['PREPARING MATCH', 'LOCK DELAY / HANDLING APPLIED', 86],
      ['READY', 'LAUNCHING BATTLE', 100],
    ];
    const stepDelay = options.stepDelay ?? LOADING_TIMING.stepDelay;
    const finalDelay = options.finalDelay ?? LOADING_TIMING.finalDelay;
    const startDelay = options.startDelay ?? LOADING_TIMING.startDelay;

    screen.classList.remove('hidden');
    screen.classList.remove('loading-complete');
    fill.style.width = '0%';
    bar?.style.setProperty('--loading-pct', '0%');
    this.paintLoadingBlocks(0);
    this.startLoadingTCore(options.tCoreStep ?? LOADING_TIMING.tCoreStep);

    await sleep(startDelay);
    for (let i = 0; i < steps.length; i += 1) {
      const [label, detail, pct] = steps[i];
      text.textContent = label;
      if (sub) sub.textContent = detail;
      fill.style.width = `${pct}%`;
      bar?.style.setProperty('--loading-pct', `${pct}%`);
      this.paintLoadingBlocks(pct);
      if (i < steps.length - 1) await sleep(stepDelay);
    }

    await this.finishLoadingTCoreCycle();
    screen.classList.add('loading-complete');
    await sleep(finalDelay);
    screen.classList.add('hidden');
    screen.classList.remove('loading-complete');
    done?.();
  }



  startLoadingTCore(stepMs = LOADING_TIMING.tCoreStep) {
    const core = document.querySelector('.loading-t-core');
    if (!core) return;
    this.stopLoadingTCore({ snap: true });
    this.loadingTStepMs = stepMs;
    this.loadingTAngle = 0;
    core.classList.add('no-transition');
    core.style.setProperty('--loading-t-angle', '0deg');
    // Force style flush so the next rotation always starts from down.
    core.getBoundingClientRect();
    core.classList.remove('no-transition');

    this.loadingTTimer = setInterval(() => {
      this.rotateLoadingTCoreOnce();
    }, this.loadingTStepMs);
  }

  rotateLoadingTCoreOnce() {
    const core = document.querySelector('.loading-t-core');
    if (!core) return;
    this.loadingTAngle += 90;
    core.style.setProperty('--loading-t-angle', `${this.loadingTAngle}deg`);
  }

  stopLoadingTCore(options = {}) {
    const { snap = false } = options;
    if (this.loadingTTimer) {
      clearInterval(this.loadingTTimer);
      this.loadingTTimer = null;
    }
    const core = document.querySelector('.loading-t-core');
    if (!core) return;

    if (!snap) return;
    this.loadingTAngle = 0;
    core.classList.add('no-transition');
    core.style.setProperty('--loading-t-angle', '0deg');
    core.getBoundingClientRect();
    core.classList.remove('no-transition');
  }

  async finishLoadingTCoreCycle() {
    if (this.loadingTTimer) {
      clearInterval(this.loadingTTimer);
      this.loadingTTimer = null;
    }
    const core = document.querySelector('.loading-t-core');
    if (!core) return;

    const normalized = ((this.loadingTAngle % 360) + 360) % 360;
    if (normalized === 0) return;

    const remainingTurns = (360 - normalized) / 90;
    for (let i = 0; i < remainingTurns; i += 1) {
      this.rotateLoadingTCoreOnce();
      await sleep(this.loadingTStepMs);
    }
  }

  paintLoadingBlocks(percent) {
    const blocks = Array.from(document.querySelectorAll('#loading-bar > span'));
    const filled = Math.round((Math.max(0, Math.min(100, percent)) / 100) * blocks.length);
    blocks.forEach((block, index) => {
      block.classList.toggle('filled', index < filled);
      block.style.setProperty('--block-delay', `${index * 42}ms`);
    });
  }
}
