export class PauseButtonFeedback {
  constructor({ animationMs = 680, typeMs = 18, lineDelayMs = 78 } = {}) {
    this.animationMs = animationMs;
    this.typeMs = typeMs;
    this.lineDelayMs = lineDelayMs;
    this.bound = false;
    this.bootToken = 0;
    this.bootRunning = false;
  }

  init() {
    if (this.bound) return;
    this.bound = true;
    const buttons = this.buttons;
    if (!buttons.length) return;
    this.resetBootContent({ keepLabels: true });
    this.setSelection(buttons[0]);
    buttons.forEach((button) => {
      button.addEventListener('pointerenter', () => this.setSelection(button));
      button.addEventListener('focus', () => this.setSelection(button));
    });
  }

  get overlay() {
    return document.getElementById('pause-overlay');
  }

  get title() {
    return document.querySelector('.pause-title');
  }

  get buttons() {
    return Array.from(document.querySelectorAll('.pause-i-btn'));
  }

  resetBootContent({ keepLabels = false } = {}) {
    const overlay = this.overlay;
    const title = this.title;
    const buttons = this.buttons;
    overlay?.classList.remove('pause-booting', 'pause-ready');
    if (title) title.textContent = keepLabels ? (title.dataset.label || 'PAUSED') : '';
    buttons.forEach((button) => {
      const span = button.querySelector('span');
      if (span) span.textContent = keepLabels ? (button.dataset.label || '') : '';
      button.classList.remove('line-loading', 'line-loaded', 'i-commit');
    });
  }

  cancelBoot() {
    this.bootToken += 1;
    this.bootRunning = false;
    this.resetBootContent({ keepLabels: true });
  }

  async runBootSequence() {
    const overlay = this.overlay;
    const title = this.title;
    const buttons = this.buttons;
    if (!overlay || overlay.classList.contains('hidden') || !title || !buttons.length) return;

    // v42.2: Pause boot is now explicit. No MutationObserver is used, so class
    // changes made by the boot animation can never recursively trigger another
    // boot sequence and lock the tab.
    this.bootRunning = true;
    const token = ++this.bootToken;

    overlay.classList.remove('pause-ready');
    overlay.classList.add('pause-booting');
    title.textContent = '';
    buttons.forEach((button) => {
      const span = button.querySelector('span');
      if (span) span.textContent = '';
      button.classList.remove('line-loading', 'line-loaded', 'i-commit');
    });

    await wait(45);
    if (!this.isBootValid(token)) return;
    await typeText(title, title.dataset.label || 'PAUSED', this.typeMs, () => this.isBootValid(token));
    if (!this.isBootValid(token)) return;

    buttons.forEach((button, index) => {
      window.setTimeout(async () => {
        if (!this.isBootValid(token)) return;
        const span = button.querySelector('span');
        button.classList.add('line-loading');
        await typeText(span, button.dataset.label || '', Math.max(10, this.typeMs - 5), () => this.isBootValid(token));
        if (!this.isBootValid(token)) return;
        button.classList.remove('line-loading');
        button.classList.add('line-loaded');
      }, 70 + index * this.lineDelayMs);
    });

    window.setTimeout(() => {
      if (!this.isBootValid(token)) return;
      overlay.classList.remove('pause-booting');
      overlay.classList.add('pause-ready');
      this.setSelection(buttons[0]);
      this.bootRunning = false;
    }, 70 + buttons.length * this.lineDelayMs + 260);
  }

  isBootValid(token) {
    const overlay = this.overlay;
    return token === this.bootToken && Boolean(overlay) && !overlay.classList.contains('hidden');
  }

  setSelection(selectedButton) {
    this.buttons.forEach((button) => {
      button.classList.toggle('i-selected', button === selectedButton);
    });
  }

  async play(button) {
    if (!button) return;
    this.setSelection(button);
    button.classList.remove('i-commit');
    void button.offsetWidth;
    button.classList.add('i-commit');

    // Return while the I-piece is still assembled, so the action can execute
    // before the visual state springs back to the selected resting state.
    await wait(Math.max(0, this.animationMs - 90));
    window.setTimeout(() => {
      button.classList.remove('i-commit');
    }, 260);
  }
}

async function typeText(element, text, delayMs, shouldContinue = () => true) {
  if (!element) return;
  element.textContent = '';
  for (const ch of String(text)) {
    if (!shouldContinue()) return;
    element.textContent += ch;
    await wait(delayMs);
  }
}

function wait(ms) {
  return new Promise(resolve => window.setTimeout(resolve, ms));
}
