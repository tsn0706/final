export class PlayerInputController {
  constructor({ player, settings, isBlocked, onLock, onEscape, onTSpinReady }) {
    this.player = player;
    this.settings = settings;
    this.isBlocked = isBlocked;
    this.onLock = onLock;
    this.onEscape = onEscape;
    this.onTSpinReady = onTSpinReady;
    this.reset();

    window.addEventListener('keydown', (e) => this.onKeyDown(e), true);
    window.addEventListener('keyup', (e) => this.onKeyUp(e), true);
  }

  reset() {
    this.state = { left: false, right: false, soft: false, activeDir: 0, dasAcc: 0, arrAcc: 0 };
  }

  onKeyDown(e) {
    if (document.getElementById('settings-dialog')?.open) return;
    if (e.code === this.settings.keys.menu) { e.preventDefault(); this.onEscape(); return; }
    const k = this.settings.keys;
    if (!Object.values(k).includes(e.code)) return;
    e.preventDefault();
    if (this.isBlocked() || this.player.dead) return;

    if (e.code === k.left) {
      if (!this.state.left) this.activateHorizontal(-1);
      this.state.left = true;
      return;
    }
    if (e.code === k.right) {
      if (!this.state.right) this.activateHorizontal(1);
      this.state.right = true;
      return;
    }
    if (e.code === k.soft) { this.state.soft = true; return; }

    if (e.repeat) return;
    let result = null;
    if (e.code === k.cw) this.tryRotate(1);
    else if (e.code === k.ccw) this.tryRotate(-1);
    else if (e.code === k.rot180) this.tryRotate(2);
    else if (e.code === k.hold) this.player.holdPiece();
    else if (e.code === k.hard) result = this.player.hardDrop();
    if (result) this.onLock(result);
  }

  tryRotate(dir) {
    const rotated = this.player.rotate(dir);
    if (rotated && this.player.detectTSpin() && this.player.wouldCurrentLockClearLines() > 0) this.onTSpinReady?.(this.player);
    return rotated;
  }

  onKeyUp(e) {
    const k = this.settings.keys;
    if (e.code === k.left) {
      this.state.left = false;
      if (this.state.activeDir === -1) {
        if (this.state.right) this.activateHorizontal(1);
        else this.state.activeDir = 0;
      }
    } else if (e.code === k.right) {
      this.state.right = false;
      if (this.state.activeDir === 1) {
        if (this.state.left) this.activateHorizontal(-1);
        else this.state.activeDir = 0;
      }
    } else if (e.code === k.soft) {
      this.state.soft = false;
    }
  }

  activateHorizontal(dir) {
    this.state.activeDir = dir;
    this.state.dasAcc = 0;
    this.state.arrAcc = 0;
    this.player.move(dir, 0, true);
  }

  updateHorizontal(dt) {
    if (!this.state.activeDir || this.isBlocked() || this.player.dead) return;
    this.state.dasAcc += dt;
    if (this.state.dasAcc < this.settings.dasMs) return;

    if (this.settings.arrMs <= 0) {
      while (this.player.move(this.state.activeDir, 0, true)) {}
      return;
    }
    this.state.arrAcc += dt;
    while (this.state.arrAcc >= this.settings.arrMs) {
      this.player.move(this.state.activeDir, 0, true);
      this.state.arrAcc -= this.settings.arrMs;
    }
  }

  get softDropping() {
    return this.state.soft;
  }
}
