import { W, VISIBLE_H, blocks, shapeCells, COLORS } from './pieces.js';

const SPAWN_VIEW_ROWS = 3; // 主棋盤上方保留 3 格高度作為透明出生視窗。
const DISPLAY_H = VISIBLE_H + SPAWN_VIEW_ROWS;
const HIDDEN_VISIBLE_TOP = 40; // 額外顯示 row 20~39 的方塊；背景不畫，超出畫面就讓它自然溢出。
const HOLD_PREVIEW_CELL = 18;
const NEXT_PREVIEW_CELL = 20;
const NEXT_PREVIEW_START_Y = 49;
const NEXT_PREVIEW_STEP_Y = 77;
const visibleFieldCache = new Map();

export class Renderer {
  constructor(ids) {
    this.playerBoardCanvas = document.getElementById(ids.playerBoard);
    this.aiBoardCanvas = document.getElementById(ids.aiBoard);
    this.playerBoard = this.playerBoardCanvas.getContext('2d');
    this.aiBoard = this.aiBoardCanvas.getContext('2d');
    this.playerHidden = createHiddenBoardLayer(this.playerBoardCanvas).getContext('2d');
    this.aiHidden = createHiddenBoardLayer(this.aiBoardCanvas).getContext('2d');
    this.playerHold = document.getElementById(ids.playerHold).getContext('2d');
    this.aiHold = document.getElementById(ids.aiHold).getContext('2d');
    this.playerNext = document.getElementById(ids.playerNext).getContext('2d');
    this.aiNext = document.getElementById(ids.aiNext).getContext('2d');
    this.shadowEnabled = true;
  }

  drawGame(ctx, game, matchState = null, side = null) {
    const cell = ctx.canvas.width / W;
    const boardTop = SPAWN_VIEW_ROWS * cell;
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);

    // 上方 row 20~22 是出生/危險提示區：完全不畫網格、不畫外框。
    // 下方 row 0~19 是正式可視區：像 TETR.IO 一樣從分割線開始畫網格與外框。
    // 出生區保持透明，避免為了遮背景出現突兀黑色矩形；
    // 正式 20 格可視區會在 drawVisibleField 內單獨鋪底。
    drawVisibleField(ctx, cell, boardTop, VISIBLE_H);

    const lockedRows = game.dead ? getFieldLockRows(matchState) : 0;
    for (let y = 0; y < VISIBLE_H; y++) {
      for (let x = 0; x < W; x++) {
        const v = game.board[y][x];
        if (!v) continue;
        const color = game.dead ? lockedCellColor(y, lockedRows) : (COLORS[v] || COLORS.G);
        drawCell(ctx, x, yToScreen(y, cell), cell, color, false, game.dead && y >= 0 && y < lockedRows);
      }
    }

    const roundStarting = !!(matchState && matchState.roundStarting);
    const revealCurrent = !roundStarting || !!(matchState && matchState.roundGo);
    const hideWinnerCurrent = shouldHideWinnerCurrent(matchState, side, game);
    if (game.current && !game.dead && revealCurrent && !hideWinnerCurrent) {
      const gy = game.ghostY();
      if (this.shadowEnabled) {
        for (const [x, y] of blocks(game.current.piece, game.current.x, gy, game.current.rot)) {
          if (isVisibleFieldY(y)) drawCell(ctx, x, yToScreen(y, cell), cell, COLORS.ghost, true);
        }
      }
      for (const [x, y] of blocks(game.current.piece, game.current.x, game.current.y, game.current.rot)) {
        if (isVisibleFieldY(y)) drawCell(ctx, x, yToScreen(y, cell), cell, COLORS[game.current.piece]);
      }
    } else if (game.current && game.dead) {
      for (const [x, y] of blocks(game.current.piece, game.current.x, game.current.y, game.current.rot)) {
        if (isVisibleFieldY(y)) drawCell(ctx, x, yToScreen(y, cell), cell, hiddenLockedCellColor(), false, true);
      }
    }

    if (!game.dead && game.spawnDanger && game.spawnDanger()) {
      drawSpawnWarning(ctx, game, cell);
    }

    if (game.dead) {
      drawFieldLockSweep(ctx, cell, boardTop, matchState);
    }

    if (matchState && matchState.roundGo && !game.dead) {
      drawGoText(ctx, cell, boardTop);
    }
  }

  drawMini(ctx, piece, matchState = null) {
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    if (!piece) return;
    const progress = getStartRevealProgress(matchState);
    ctx.save();
    if (progress < 1) {
      ctx.beginPath();
      ctx.rect(0, ctx.canvas.height * (1 - progress), ctx.canvas.width, ctx.canvas.height * progress);
      ctx.clip();
    }
    drawPiecePreview(ctx, piece, ctx.canvas.width / 2, ctx.canvas.height / 2 + 5, HOLD_PREVIEW_CELL);
    ctx.restore();
  }

  drawNext(ctx, queue, matchState = null) {
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    const pieces = queue.slice(0, 5);
    const cell = NEXT_PREVIEW_CELL;
    const progress = getStartRevealProgress(matchState);
    ctx.save();
    if (progress < 1) {
      ctx.beginPath();
      ctx.rect(0, ctx.canvas.height * (1 - progress), ctx.canvas.width, ctx.canvas.height * progress);
      ctx.clip();
    }
    pieces.forEach((p, i) => {
      drawPiecePreview(ctx, p, ctx.canvas.width / 2, NEXT_PREVIEW_START_Y + i * NEXT_PREVIEW_STEP_Y, cell);
    });
    ctx.restore();
  }

  render(player, ai, matchState = null) {
    this.drawGame(this.playerBoard, player, matchState, 'player');
    this.drawGame(this.aiBoard, ai, matchState, 'ai');
    drawHiddenRows(this.playerHidden, player, matchState, 'player');
    drawHiddenRows(this.aiHidden, ai, matchState, 'ai');
    this.drawMini(this.playerHold, player.hold, matchState);
    this.drawMini(this.aiHold, ai.hold, matchState);
    this.drawNext(this.playerNext, player.queue, matchState);
    this.drawNext(this.aiNext, ai.queue, matchState);
  }
}


function shouldHideWinnerCurrent(matchState = null, side = null, game = null) {
  if (!matchState || !side || !game || game.dead) return false;
  if (!matchState.roundLocked) return false;
  const winner = matchState.lastRoundResult?.winner;
  return winner === side;
}

function getStartRevealProgress(matchState = null) {
  if (!matchState || !matchState.roundStarting) return 1;
  if (matchState.roundGo || matchState.roundStartScanComplete) return 1;
  return Math.max(0, Math.min(1, matchState.roundStartProgress ?? 0));
}

function hiddenLockedCellColor() {
  return 'rgb(32, 34, 39)';
}


function createHiddenBoardLayer(boardCanvas) {
  const existing = boardCanvas.parentElement?.querySelector(`canvas[data-hidden-layer-for="${boardCanvas.id}"]`);
  if (existing) return existing;
  const cell = boardCanvas.width / W;
  const hiddenRows = HIDDEN_VISIBLE_TOP - VISIBLE_H;
  const layer = document.createElement('canvas');
  layer.width = boardCanvas.width;
  layer.height = hiddenRows * cell;
  layer.className = 'hidden-board-layer';
  layer.dataset.hiddenLayerFor = boardCanvas.id;
  layer.style.setProperty('--hidden-board-top', `${-(hiddenRows - SPAWN_VIEW_ROWS) * cell}px`);
  boardCanvas.parentElement?.appendChild(layer);
  return layer;
}

function drawHiddenRows(ctx, game, matchState = null, side = null) {
  const cell = ctx.canvas.width / W;
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  const hiddenRows = HIDDEN_VISIBLE_TOP - VISIBLE_H;
  const toHiddenY = (y) => (HIDDEN_VISIBLE_TOP - 1 - y) * cell;

  for (let y = VISIBLE_H; y < HIDDEN_VISIBLE_TOP; y++) {
    const row = game.board[y];
    if (!row) continue;
    for (let x = 0; x < W; x++) {
      const v = row[x];
      if (!v) continue;
      const color = game.dead ? hiddenLockedCellColor() : (COLORS[v] || COLORS.G);
      drawCell(ctx, x, toHiddenY(y), cell, color, false, game.dead);
    }
  }

  const roundStarting = !!(matchState && matchState.roundStarting);
  const revealCurrent = !roundStarting || !!(matchState && matchState.roundGo);
  const hideWinnerCurrent = shouldHideWinnerCurrent(matchState, side, game);
  if (game.current && (revealCurrent || game.dead) && !hideWinnerCurrent) {
    for (const [x, y] of blocks(game.current.piece, game.current.x, game.current.y, game.current.rot)) {
      if (!isHiddenDisplayY(y) || x < 0 || x >= W) continue;
      const color = game.dead ? hiddenLockedCellColor() : COLORS[game.current.piece];
      drawCell(ctx, x, toHiddenY(y), cell, color, false, game.dead);
    }
  }
}

function drawGoText(ctx, cell, boardTop) {
  ctx.save();
  ctx.font = `bold ${Math.max(38, cell * 1.7)}px Impact, Haettenschweiler, Arial Narrow Bold, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(245,252,255,.96)';
  ctx.shadowColor = 'rgba(105, 225, 255, .82)';
  ctx.shadowBlur = 18;
  ctx.fillText('GO', ctx.canvas.width / 2, boardTop + (VISIBLE_H * cell) / 2);
  ctx.restore();
}

function isDrawableY(y) {
  return y >= 0 && y < HIDDEN_VISIBLE_TOP;
}

function isVisibleFieldY(y) {
  return y >= 0 && y < VISIBLE_H;
}

function isSpawnViewY(y) {
  return y >= VISIBLE_H && y < VISIBLE_H + SPAWN_VIEW_ROWS;
}

function isHiddenDisplayY(y) {
  return y >= VISIBLE_H && y < HIDDEN_VISIBLE_TOP;
}

function yToScreen(y, cell) {
  return (DISPLAY_H - 1 - y) * cell;
}

function getPreviewCells(piece) {
  const cells = shapeCells(piece, 0);
  const xs = cells.map(([x]) => x);
  const ys = cells.map(([, y]) => y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  return cells.map(([x, y]) => [x - minX, maxY - y, maxX - minX + 1, maxY - minY + 1]);
}

function drawPiecePreview(ctx, piece, centerX, centerY, cell) {
  const preview = getPreviewCells(piece);
  const width = preview[0][2];
  const height = preview[0][3];
  const ox = centerX - (width * cell) / 2;
  const oy = centerY - (height * cell) / 2;
  for (const [x, y] of preview) drawCellAt(ctx, ox + x * cell, oy + y * cell, cell, COLORS[piece]);
}

function drawSpawnWarning(ctx, game, cell) {
  const nextPiece = game.queue && game.queue.length ? game.queue[0] : (game.current && game.current.piece);
  if (!nextPiece || !game.spawnCells) return;
  const cells = game.spawnCells(nextPiece);
  const pulse = 0.55 + 0.25 * Math.sin(performance.now() / 110);
  ctx.save();
  ctx.lineWidth = 4;
  ctx.strokeStyle = `rgba(255,80,80,${Math.min(1, pulse + .2).toFixed(3)})`;
  ctx.fillStyle = `rgba(255,80,80,${Math.min(1, pulse + .3).toFixed(3)})`;
  ctx.font = `bold ${Math.max(14, cell * .72)}px Impact, system-ui`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const [x, y] of cells) {
    // Spawn warning lives in the 3-row transparent spawn view above the visible field.
    // v54 graphics patches accidentally only allowed 0..19, so the warning vanished.
    if (!(isVisibleFieldY(y) || isSpawnViewY(y)) || x < 0 || x >= W) continue;
    const sx = x * cell;
    const sy = yToScreen(y, cell);
    const blocked = game.board[y] && game.board[y][x];
    ctx.globalAlpha = blocked ? 1 : .78;
    ctx.strokeRect(sx + 3, sy + 3, cell - 6, cell - 6);
    ctx.globalAlpha = blocked ? 1 : .82;
    ctx.fillText('×', sx + cell / 2, sy + cell / 2 + 1);
  }
  ctx.restore();
}


function getFieldLockRows(matchState = null) {
  const elapsed = matchState && matchState.roundEndTime ? performance.now() - matchState.roundEndTime : 999;
  const progress = Math.max(0, Math.min(1, elapsed / 520));
  return Math.max(1, Math.ceil(progress * VISIBLE_H));
}

function lockedCellColor(y, lockedRows) {
  const depth = Math.max(0, Math.min(1, y / Math.max(1, lockedRows - 1)));
  const v = Math.round(28 + depth * 15);
  return `rgb(${v}, ${v + 2}, ${v + 7})`;
}

function drawFieldLockSweep(ctx, cell, top, matchState = null) {
  const rows = getFieldLockRows(matchState);
  ctx.save();
  for (let r = 0; r < rows; r++) {
    const sy = top + (VISIBLE_H - 1 - r) * cell;
    const age = r / Math.max(1, VISIBLE_H - 1);
    const alpha = 0.34 - age * 0.08;
    ctx.fillStyle = `rgba(8, 10, 14, ${alpha.toFixed(3)})`;
    ctx.fillRect(0, sy, ctx.canvas.width, cell);
    ctx.strokeStyle = 'rgba(78, 86, 98, .34)';
    ctx.lineWidth = 1;
    ctx.strokeRect(0, sy, ctx.canvas.width, cell);
  }
  ctx.restore();
}

function drawVisibleField(ctx, cell, top = 0, rows = VISIBLE_H) {
  const key = `${ctx.canvas.width}x${ctx.canvas.height}:${cell}:${top}:${rows}`;
  let layer = visibleFieldCache.get(key);
  if (!layer) {
    layer = document.createElement('canvas');
    layer.width = ctx.canvas.width;
    layer.height = ctx.canvas.height;
    const c = layer.getContext('2d');
    c.save();
    const height = rows * cell;
    c.fillStyle = 'rgba(4, 7, 13, .96)';
    c.fillRect(0, top, layer.width, height);
    c.strokeStyle = 'rgba(255,255,255,.38)';
    c.lineWidth = 1;
    for (let x = 0; x <= W; x++) {
      c.beginPath(); c.moveTo(x * cell, top); c.lineTo(x * cell, top + height); c.stroke();
    }
    for (let y = 0; y <= rows; y++) {
      c.beginPath(); c.moveTo(0, top + y * cell); c.lineTo(layer.width, top + y * cell); c.stroke();
    }
    c.strokeStyle = 'rgba(255,255,255,.95)';
    c.lineWidth = 3;
    c.strokeRect(0, top, layer.width, height);
    c.fillStyle = 'rgba(255,255,255,.92)';
    c.font = 'bold 11px system-ui, sans-serif';
    c.textAlign = 'right';
    c.fillText('VISIBLE FIELD', layer.width - 6, top + 13);
    c.restore();
    visibleFieldCache.set(key, layer);
  }
  ctx.drawImage(layer, 0, 0);
}
function drawCell(ctx, x, y, cell, color, ghost = false, locked = false) { drawCellAt(ctx, x * cell, y, cell, color, ghost, locked); }
function drawCellAt(ctx, px, py, cell, color, ghost = false, locked = false) {
  ctx.fillStyle = color;
  ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
  ctx.strokeStyle = locked ? 'rgba(150,160,172,.18)' : (ghost ? 'rgba(255,255,255,.35)' : 'rgba(255,255,255,.22)');
  ctx.lineWidth = 2;
  ctx.strokeRect(px + 4, py + 4, cell - 8, cell - 8);
  ctx.fillStyle = locked ? 'rgba(255,255,255,.08)' : (ghost ? 'rgba(255,255,255,.10)' : 'rgba(255,255,255,.20)');
  ctx.fillRect(px + 3, py + 3, cell - 6, Math.max(2, cell * .16));
}
