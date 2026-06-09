export const BACKGROUND_SHAPES = {
  I: [[0,1],[1,1],[2,1],[3,1]],
  O: [[1,1],[2,1],[1,2],[2,2]],
  T: [[1,1],[0,2],[1,2],[2,2]],
  S: [[1,1],[2,1],[0,2],[1,2]],
  Z: [[0,1],[1,1],[1,2],[2,2]],
  J: [[0,1],[0,2],[1,2],[2,2]],
  L: [[2,1],[0,2],[1,2],[2,2]],
};

export const BACKGROUND_COLORS = {
  I: '#58d9ff',
  O: '#ffe066',
  T: '#c77dff',
  S: '#62f58f',
  Z: '#ff6b8a',
  J: '#58a6ff',
  L: '#ffad5c',
};

export const BACKGROUND_COLOR_RGB = {
  I: '88, 217, 255',
  O: '255, 224, 102',
  T: '199, 125, 255',
  S: '98, 245, 143',
  Z: '255, 107, 138',
  J: '88, 166, 255',
  L: '255, 173, 92',
};

export const BACKGROUND_PIECES = Object.keys(BACKGROUND_SHAPES);

export const BACKGROUND_LAYERS = [
  {
    name: 'near',
    count: 28,
    size: [68, 170],
    speed: [16, 50],
    opacity: [0.20, 0.36],
    drift: [8, 24],
    mouse: 0.78,
    trail: [0.82, 1.32],
  },
];
