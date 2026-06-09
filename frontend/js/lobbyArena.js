import { $ } from './dom.js';
import { AI_PROFILES, getDefaultAiProfile } from './aiProfiles.js';
import { ArenaProfileTerminal } from './arenaProfileTerminal.js';

export class LobbyArena {
  constructor({ settings, onStart }) {
    this.settings = settings;
    this.onStart = onStart;
    this.selected = getDefaultAiProfile();
    this.suppressCardClick = false;
    this.isStartingBattle = false;
  }

  init() {
    this.bindCards();
    this.bindCardRailDrag();
    this.prepareActivationLines();
    this.profileTerminal = new ArenaProfileTerminal({ settings: this.settings });
    this.profileTerminal.init();
    $('btn-arena-start').addEventListener('click', () => {
      this.profileTerminal.deploy((profile) => this.onStart(profile));
    });
    this.select(getDefaultAiProfile().id);
  }

  getSelectedProfile() {
    return this.selected;
  }

  bindCards() {
    for (const profile of AI_PROFILES) {
      const card = document.querySelector(`[data-ai-card="${profile.id}"]`);
      if (!card) continue;
      card.addEventListener('click', () => {
        if (this.suppressCardClick) {
          this.suppressCardClick = false;
          return;
        }
        this.select(profile.id);
      });
      card.addEventListener('dblclick', (event) => {
        event.preventDefault();
        if (this.suppressCardClick || profile.locked || this.isStartingBattle) return;
        this.select(profile.id);
        this.startFromCard(profile, card);
      });
    }
  }

  bindCardRailDrag() {
    const rail = document.querySelector('.arena-cards');
    if (!rail) return;

    let pointerDown = false;
    let startX = 0;
    let startScrollLeft = 0;
    let lastX = 0;
    let lastTime = 0;
    let velocity = 0;
    let dragged = false;
    let motionFrame = 0;
    let targetScroll = rail.scrollLeft;
    const dragThreshold = 12;
    const friction = 0.93;
    const wheelStrength = 0.92;

    const maxScroll = () => Math.max(0, rail.scrollWidth - rail.clientWidth);
    const clampScroll = (value) => Math.max(0, Math.min(value, maxScroll()));

    const stopMotion = () => {
      if (motionFrame) cancelAnimationFrame(motionFrame);
      motionFrame = 0;
      rail.classList.remove('momentum', 'wheel-scrolling');
    };

    const animateToTarget = () => {
      const diff = targetScroll - rail.scrollLeft;
      rail.scrollLeft += diff * 0.16;
      if (Math.abs(diff) > 0.45) {
        motionFrame = requestAnimationFrame(animateToTarget);
      } else {
        rail.scrollLeft = targetScroll;
        motionFrame = 0;
        rail.classList.remove('wheel-scrolling');
      }
    };

    const startTargetMotion = () => {
      if (!motionFrame) motionFrame = requestAnimationFrame(animateToTarget);
    };

    const startMomentum = (initialVelocity) => {
      stopMotion();
      let v = initialVelocity;
      if (Math.abs(v) < 0.08) return;
      rail.classList.add('momentum');
      let last = performance.now();
      const tick = (now) => {
        const dt = Math.min(32, now - last || 16);
        last = now;
        const next = clampScroll(rail.scrollLeft + v * dt);
        const hitEdge = next <= 0 || next >= maxScroll();
        rail.scrollLeft = next;
        v *= hitEdge ? 0.45 : friction;
        if (Math.abs(v) > 0.025 && !hitEdge) {
          motionFrame = requestAnimationFrame(tick);
        } else {
          rail.classList.remove('momentum');
          motionFrame = 0;
          targetScroll = rail.scrollLeft;
        }
      };
      motionFrame = requestAnimationFrame(tick);
    };

    rail.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      stopMotion();
      pointerDown = true;
      dragged = false;
      velocity = 0;
      startX = event.clientX;
      lastX = event.clientX;
      lastTime = performance.now();
      startScrollLeft = rail.scrollLeft;
      targetScroll = rail.scrollLeft;
    });

    rail.addEventListener('pointermove', (event) => {
      if (!pointerDown) return;
      const dx = event.clientX - startX;
      const now = performance.now();
      const dt = Math.max(1, now - lastTime);
      if (!dragged && Math.abs(dx) < dragThreshold) return;
      if (!dragged) {
        dragged = true;
        this.suppressCardClick = true;
        rail.classList.add('dragging');
        rail.setPointerCapture?.(event.pointerId);
      }
      event.preventDefault();
      rail.scrollLeft = clampScroll(startScrollLeft - dx);
      targetScroll = rail.scrollLeft;
      velocity = -(event.clientX - lastX) / dt;
      lastX = event.clientX;
      lastTime = now;
    });

    const finishDrag = (event) => {
      if (!pointerDown) return;
      pointerDown = false;
      rail.classList.remove('dragging');
      if (event?.pointerId !== undefined) rail.releasePointerCapture?.(event.pointerId);
      if (dragged) {
        startMomentum(velocity);
        window.setTimeout(() => { this.suppressCardClick = false; }, 160);
      }
    };

    rail.addEventListener('pointerup', finishDrag);
    rail.addEventListener('pointercancel', finishDrag);
    rail.addEventListener('pointerleave', finishDrag);

    rail.addEventListener('wheel', (event) => {
      const delta = Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
      if (!delta) return;
      event.preventDefault();
      if (rail.classList.contains('dragging')) return;
      targetScroll = clampScroll(targetScroll + delta * wheelStrength);
      rail.classList.add('wheel-scrolling');
      startTargetMotion();
    }, { passive: false });
  }

  select(id) {
    const profile = AI_PROFILES.find((item) => item.id === id) || getDefaultAiProfile();
    const nextCard = document.querySelector(`[data-ai-card="${profile.id}"]`);
    const previousCard = document.querySelector('[data-ai-card].selected');
    this.selected = profile;

    document.querySelectorAll('[data-ai-card]').forEach((card) => {
      const isSelected = card.dataset.aiCard === profile.id;
      card.classList.toggle('selected', isSelected);
    });

    if (previousCard && previousCard !== nextCard) {
      this.runActivation(previousCard, false);
    }
    if (nextCard && !profile.locked) {
      this.runActivation(nextCard, true);
    }

    this.profileTerminal?.loadProfile(profile);
  }

  prepareActivationLines() {
    document.querySelectorAll('.ai-card__activation path').forEach((path) => {
      const length = path.getTotalLength();
      path.dataset.length = String(length);
      path.style.strokeDasharray = String(length);
      path.style.strokeDashoffset = String(length);
    });
  }

  runActivation(card, activate) {
    if (!card || card.classList.contains('locked')) return;
    const paths = Array.from(card.querySelectorAll('.ai-card__activation path'));
    if (!paths.length) return;

    const runId = String(Date.now() + Math.random());
    card.dataset.activationRun = runId;
    paths.forEach((path) => path.getAnimations().forEach((animation) => animation.cancel()));

    const ordered = paths.sort((a, b) => Number(a.dataset.step) - Number(b.dataset.step));
    const sequence = activate ? ordered : ordered.slice().reverse();
    const stepDuration = 300;
    const stepGap = 120;
    const total = (sequence.length - 1) * stepGap + stepDuration + 80;

    card.classList.add('activation-active');
    card.classList.toggle('activation-reversing', !activate);
    if (activate) {
      card.classList.remove('activation-complete', 'activation-reversing');
    }

    sequence.forEach((path, index) => {
      const length = Number(path.dataset.length || path.getTotalLength());
      const from = activate ? length : 0;
      const to = activate ? 0 : length;
      path.style.strokeDasharray = String(length);
      path.style.strokeDashoffset = String(from);
      const animation = path.animate(
        [{ strokeDashoffset: from }, { strokeDashoffset: to }],
        {
          duration: stepDuration,
          delay: index * stepGap,
          easing: 'cubic-bezier(.16, .84, .28, 1)',
          fill: 'forwards',
        }
      );
      animation.finished.then(() => {
        if (card.dataset.activationRun === runId) {
          path.style.strokeDashoffset = String(to);
        }
      }).catch(() => {});
    });

    window.setTimeout(() => {
      if (card.dataset.activationRun !== runId) return;
      card.classList.toggle('activation-complete', activate);
      card.classList.remove('activation-reversing');
      if (!activate) {
        card.classList.remove('activation-active');
        paths.forEach((path) => {
          const length = Number(path.dataset.length || path.getTotalLength());
          path.style.strokeDashoffset = String(length);
        });
      }
    }, total);
  }


  startFromCard(profile, card) {
    if (profile.locked || this.isStartingBattle) return;
    this.isStartingBattle = true;
    card.classList.add('direct-starting');
    this.profileTerminal?.commitPps({ animateIfChanged: false });
    window.setTimeout(() => {
      card.classList.remove('direct-starting');
      this.isStartingBattle = false;
      this.onStart(profile);
    }, 260);
  }

}
