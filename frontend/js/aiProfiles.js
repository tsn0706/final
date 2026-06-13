export const AI_PROFILES = [
  {
    id: 'no-tspin',
    name: '40L Player',
    subtitle: 'Sprint Trainer',
    portrait: 'I',
    portraitType: 'stacker',
    meta: {
      type: 'SPRINT TRAINER',
      style: 'STACKING / TETRIS',
      tspin: 'DISABLED',
    },
    description: 'A traditional speed-focused AI based on 40L Sprint fundamentals. It prioritizes stable stacking, fast line clears, and Tetris attacks without actively using T-Spins.',
    locked: false,
    botKind: 'builtin-basic',
  },
  {
    id: 'cheese-digger',
    name: 'Cheese Digger',
    subtitle: 'Downstack Specialist',
    portrait: 'C',
    portraitType: 'cheese-triangle',
    meta: {
      type: 'DOWNSTACK SPECIALIST',
      style: 'CHEESE DIGGING',
      tspin: 'LIMITED',
    },
    description: 'A cheese-focused training opponent built around digging and survival. It can later connect to a dedicated downstack strategy; for now it uses the built-in AI controller.',
    locked: false,
    botKind: 'builtin-basic',
  },
  {
    id: 'cold-clear',
    name: 'Cold Clear',
    subtitle: 'Reference AI',
    portrait: 'CC',
    portraitType: 'cold',
    meta: {
      type: 'REFERENCE AI',
      style: 'BALANCED / ALL-SPIN',
      tspin: 'ENABLED',
    },
    description: 'A reference-strength opponent slot. It can later connect to Cold Clear; for now it uses the built-in AI controller as the battle core.',
    locked: false,
    botKind: 'cold-clear-api',
  },
  {
    id: 'policy-v2',
    name: 'Policy v2',
    subtitle: 'Imitation MVP',
    portrait: 'V2',
    portraitType: 'policy-v2',
    meta: {
      type: 'POLICY VALUE NET',
      style: 'IMITATION / LOCAL',
      tspin: 'LEARNED',
    },
    description: 'A local policy-value imitation model using the v2 board channel architecture. This MVP uses hold, rotation, and x predictions from the backend adapter.',
    locked: false,
    botKind: 'policy-v2-api',
  },
  {
    id: 'rl-prototype',
    name: '???',
    subtitle: 'Training...',
    portrait: '?',
    portraitType: 'unknown',
    meta: {
      type: 'EXPERIMENTAL MODEL',
      style: 'TRAINING',
      tspin: 'UNKNOWN',
    },
    description: 'Reserved slot for your reinforcement-learning AI. The model is not connected yet, so this profile stays locked until your experimental model is ready.',
    locked: true,
    botKind: 'locked',
  },
];

export function getDefaultAiProfile() {
  return AI_PROFILES.find(profile => !profile.locked) || AI_PROFILES[0];
}
