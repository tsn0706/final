export class HudButtonFeedback {
  constructor({ background, animationMs = 460 } = {}) {
    this.background = background;
    this.animationMs = animationMs;
    this.bound = false;
  }

  init() {
    if (this.bound) return;
    this.bound = true;
    document.querySelectorAll('.hud-action-btn--tcore').forEach((button) => {
      button.addEventListener('pointerenter', () => this.pullBackgroundToButton(button, 0.70));
      button.addEventListener('pointermove', () => this.pullBackgroundToButton(button, 0.54));
      button.addEventListener('pointerdown', () => this.pullBackgroundToButton(button, 1.18));
    });
  }

  async playPress(button, { hold = false } = {}) {
    if (!button) return;
    button.classList.remove('tcore-release', 'tcore-pulse');
    button.classList.add('tcore-pressing');
    this.pullBackgroundToButton(button, 1.28);
    await wait(this.animationMs);
    button.classList.remove('tcore-pressing');
    if (hold) button.classList.add('tcore-held');
    else {
      button.classList.add('tcore-pulse');
      setTimeout(() => button.classList.remove('tcore-pulse'), 220);
    }
  }

  async releaseHold(button) {
    if (!button || !button.classList.contains('tcore-held')) return;
    button.classList.remove('tcore-pressing');
    button.classList.add('tcore-release');
    this.pullBackgroundToButton(button, 0.74);
    await wait(this.animationMs);
    button.classList.remove('tcore-held', 'tcore-release');
  }

  async setAiState(button, enabled) {
    if (!button) return;
    button.classList.remove('tcore-pressing', 'tcore-ai-reverse', 'tcore-pulse');
    button.classList.add(enabled ? 'tcore-pressing' : 'tcore-ai-reverse');
    this.pullBackgroundToButton(button, 1.24);
    await wait(this.animationMs);
    button.classList.remove('tcore-pressing', 'tcore-ai-reverse');
    button.classList.toggle('ai-core-on', enabled);
    button.classList.toggle('ai-core-off', !enabled);
    button.classList.add('tcore-pulse');
    setTimeout(() => button.classList.remove('tcore-pulse'), 220);
  }

  pullBackgroundToButton(button, strength = 0.6) {
    if (!this.background?.attractToPoint) return;
    const rect = button.getBoundingClientRect();
    this.background.attractToPoint(
      rect.left + rect.width / 2,
      rect.top + rect.height / 2,
      strength,
      280
    );
  }
}

function wait(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}
