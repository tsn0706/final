export const AI_PROFILES = [
  {
    id: 'no-tspin',
    name: '40L Player',
    subtitle: 'Sprint Trainer',
    portrait: 'I',
    description: 'A traditional speed-focused AI based on 40L Sprint fundamentals. It prioritizes stable stacking, fast line clears, and Tetris attacks without actively using T-Spins.',
    locked: false,
    botKind: 'builtin-basic',
  },
  {
    id: 'cheese-digger',
    name: 'Cheese Digger',
    subtitle: 'Downstack Specialist',
    portrait: 'C',
    description: 'A cheese-focused training opponent built around digging and survival. It can later connect to a dedicated downstack strategy; for now it uses the built-in AI controller.',
    locked: false,
    botKind: 'builtin-basic',
  },
  {
    id: 'cold-clear',
    name: 'Cold Clear',
    subtitle: 'Reference AI',
    portrait: '⬢',
    description: 'A reference-strength opponent slot. It can later connect to Cold Clear; for now it uses the built-in AI controller as the battle core.',
    locked: false,
    botKind: 'cold-clear-api',
  },
  {
    id: 'rl-prototype',
    name: '???',
    subtitle: 'Training...',
    portrait: '?',
    description: 'Reserved slot for your reinforcement-learning AI. The model is not connected yet, so this profile stays locked until your experimental model is ready.',
    locked: true,
    botKind: 'locked',
  },
];

export function getDefaultAiProfile() {
  return AI_PROFILES.find(profile => !profile.locked) || AI_PROFILES[0];
}
