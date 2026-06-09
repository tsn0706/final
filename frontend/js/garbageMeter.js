import { $ } from './dom.js';

export class GarbageMeterController {
  constructor({ onIncrease } = {}) {
    this.onIncrease = onIncrease || (() => {});
    this.lastPending = { player: 0, ai: 0 };
    this.state = {
      player: { signature: '' },
      ai: { signature: '' },
    };
  }

  reset() {
    for (const prefix of ['player', 'ai']) {
      const meter = $(`${prefix}-garbage-meter`);
      const packets = meter?.querySelector('.garbage-packets');
      const overflow = meter?.querySelector('.garbage-overflow');
      if (packets) packets.replaceChildren();
      if (overflow) overflow.textContent = '';
      if (meter) {
        meter.dataset.total = '';
        meter.dataset.empty = 'true';
        meter.dataset.overflow = '0';
        meter.dataset.level = 'empty';
        meter.classList.remove('danger', 'critical');
      }
      this.state[prefix] = { signature: '__reset__' };
      this.lastPending[prefix] = 0;
    }
  }

  update(prefix, queueOrPending, fallbackPending = 0) {
    const meter = $(`${prefix}-garbage-meter`);
    if (!meter) return;

    const queue = Array.isArray(queueOrPending)
      ? queueOrPending.map(v => Math.max(0, Math.floor(Number(v) || 0))).filter(Boolean)
      : (Number(queueOrPending) > 0 ? [Math.floor(Number(queueOrPending))] : []);
    const total = queue.reduce((a, b) => a + b, 0) || Math.max(0, Number(fallbackPending) || 0);

    if (total > this.lastPending[prefix]) this.onIncrease(prefix);
    this.lastPending[prefix] = total;

    const state = this.state[prefix] || (this.state[prefix] = { signature: '' });
    const packets = meter.querySelector('.garbage-packets');
    const overflowEl = meter.querySelector('.garbage-overflow');
    if (!packets) return;

    const signature = queue.join(',');
    if (state.signature !== signature) {
      const oldChildren = Array.from(packets.children);
      for (let i = 0; i < queue.length; i++) {
        let segment = oldChildren[i];
        const amount = queue[i];
        if (!segment) {
          segment = document.createElement('div');
          segment.className = 'garbage-segment-v23';
          segment.style.height = '0px';
          packets.appendChild(segment);
        }
        segment.dataset.lines = String(amount);
        if (amount >= 12 || total >= 16) segment.dataset.level = 'critical';
        else if (amount >= 8 || total >= 8) segment.dataset.level = 'danger';
        else if (amount >= 4 || total >= 4) segment.dataset.level = 'warn';
        else segment.dataset.level = 'safe';
        const targetHeight = Math.max(8, Math.min(20, amount) * 30 - 3);
        segment.style.height = `${targetHeight}px`;
      }
      for (let i = oldChildren.length - 1; i >= queue.length; i--) {
        const segment = oldChildren[i];
        segment.style.height = '0px';
        segment.style.opacity = '0';
        setTimeout(() => segment.remove(), 240);
      }
      state.signature = signature;
    }

    const overflow = Math.max(0, total - 20);
    if (overflowEl) overflowEl.textContent = overflow > 0 ? `+${overflow}` : '';

    meter.dataset.total = total > 0 ? String(total) : '';
    meter.dataset.empty = total > 0 ? 'false' : 'true';
    meter.dataset.overflow = String(overflow);
    meter.dataset.level = total >= 16 ? 'critical' : total >= 8 ? 'danger' : total > 0 ? 'warn' : 'empty';
    meter.classList.toggle('danger', total >= 8);
    meter.classList.toggle('critical', total >= 16);
  }
}
