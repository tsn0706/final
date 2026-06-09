import { HudButtonFeedback } from './hudButtonFeedback.js';
import { PauseButtonFeedback } from './pauseButtonFeedback.js';

/**
 * Facade for all button animation languages.
 *
 * HUD buttons use purple T-core feedback. Pause menu buttons use cyan I-piece
 * assembly feedback. Keeping the public methods here avoids touching main.js
 * every time either visual language is tuned.
 */
export class ButtonFeedback {
  constructor({ background } = {}) {
    this.hud = new HudButtonFeedback({ background });
    this.pause = new PauseButtonFeedback();
  }

  init() {
    this.hud.init();
    this.pause.init();
  }

  playHudPress(button, options) {
    return this.hud.playPress(button, options);
  }

  releaseHudHold(button) {
    return this.hud.releaseHold(button);
  }

  setAiCoreState(button, enabled) {
    return this.hud.setAiState(button, enabled);
  }

  setPauseSelection(button) {
    this.pause.setSelection(button);
  }

  bootPauseMenu() {
    return this.pause.runBootSequence();
  }

  cancelPauseBoot() {
    return this.pause.cancelBoot();
  }

  playPauseButton(button) {
    return this.pause.play(button);
  }
}
