import { W, H, VISIBLE_H, blocks, makeBag, getKickTable } from './pieces.js';

export const SPAWN = { x: 3, y: 20 }; // 40-row matrix; visible rows are 0..19. Spawn uses hidden rows 21~23 (1-based) without occupying row 24 unless kicked/rotated.
const DEFAULT_LOCK_DELAY_MS = 500;
const MAX_LOCK_RESETS = 15;
const SPAWN_AUTO_DROP_MS = 100;

export class Game {
  constructor(name, { bagGenerator = null } = {}) {
    this.name = name;
    this.bagGenerator = bagGenerator;
    this.reset();
  }
  setBagGenerator(bagGenerator = null) {
    this.bagGenerator = bagGenerator;
  }
  debugBoardText() {
    const rows = [];

    for (let y = 23; y >= 0; y--) {
      let row = '';
      for (let x = 0; x < W; x++) {
        const isCurrent = this.current && blocks(
          this.current.piece,
          this.current.x,
          this.current.y,
          this.current.rot
        ).some(([bx, by]) => bx === x && by === y);

        if (isCurrent) row += this.current.piece;
        else row += this.board[y][x] ? '#' : '.';
      }
      rows.push(String(y).padStart(2, '0') + ' ' + row);
    }

    return rows.join('\n');
  }

  reset() {
    this.board = Array.from({ length: H }, () => Array(W).fill(null));
    this.queue = [];
    this.refillQueue();
    this.current = null;
    this.hold = null;
    this.canHold = true;
    this.combo = -1;
    this.b2b = false;
    this.b2bCount = 0;
    this.pendingGarbage = 0;
    this.pendingGarbageQueue = [];
    this.lastAttack = 0;
    this.totalAttack = 0;
    this.lastClearStatus = [];
    this.lockDelayMs = DEFAULT_LOCK_DELAY_MS;
    this.lockAcc = 0;
    this.lockResets = 0;
    this.spawnAutoDropMs = 0;
    this.dead = false;
    this.piecesPlaced = 0;
    this.spawn();
  }

  refillQueue() {
    while (this.queue.length < 14) this.queue.push(...(this.bagGenerator ? this.bagGenerator() : makeBag()));
  }

  spawn() {
    this.refillQueue();
    const piece = this.queue.shift();
    this.current = { piece, x: SPAWN.x, y: SPAWN.y, rot: 0, lastMoveWasRotate: false, lastKick: null };
    this.lockAcc = 0;
    this.lockResets = 0;
    this.spawnAutoDropMs = SPAWN_AUTO_DROP_MS;
    this.canHold = true;
    if (!this.valid(this.current)) this.dead = true;
  }

  snapshot() {
    return {
      board: this.board.map(r => [...r]),
      current: this.current ? { ...this.current } : null,
      hold: this.hold,
      queue: [...this.queue],
      combo: this.combo,
      b2b: this.b2b,
      pendingGarbage: this.pendingGarbage,
      pendingGarbageQueue: [...(this.pendingGarbageQueue || [])],
      lastClearStatus: [...(this.lastClearStatus || [])],
      dead: this.dead,
    };
  }

  valid(state) {
    for (const [x, y] of blocks(state.piece, state.x, state.y, state.rot)) {
      if (x < 0 || x >= W || y < 0 || y >= H) return false;
      if (this.board[y][x]) return false;
    }
    return true;
  }

  move(dx, dy, playerAction = false) {
    if (this.dead) return false;
    const next = { ...this.current, x: this.current.x + dx, y: this.current.y + dy, lastMoveWasRotate: false, lastKick: null };
    if (!this.valid(next)) return false;
    this.current = next;
    if (dy < 0) {
      // Successful falling means the piece is no longer resting on the stack.
      this.lockAcc = 0;
    } else if (playerAction) {
      this.resetLockDelayIfGrounded();
    }
    return true;
  }

  rotate(dir) {
    if (this.dead) return false;
    const from = this.current.rot;
    const to = (from + dir + 4) % 4;
    const kicks = getKickTable(this.current.piece, from, to);
    for (let i = 0; i < kicks.length; i++) {
      const [kx, ky] = kicks[i];
      const next = {
        ...this.current,
        rot: to,
        x: this.current.x + kx,
        y: this.current.y + ky,
        lastMoveWasRotate: true,
        lastKick: { from, to, index: i, dx: kx, dy: ky, is180: Math.abs(dir) === 2 }
      };
      if (this.valid(next)) {
        this.current = next;
        this.resetLockDelayIfGrounded();
        return true;
      }
    }
    return false;
  }

  holdPiece() {
    if (this.dead || !this.canHold) return false;
    const old = this.current.piece;
    if (!this.hold) {
      this.hold = old;
      this.spawn();
    } else {
      [this.hold, this.current] = [old, { piece: this.hold, x: SPAWN.x, y: SPAWN.y, rot: 0, lastMoveWasRotate: false, lastKick: null }];
      this.lockAcc = 0;
      this.lockResets = 0;
      this.spawnAutoDropMs = SPAWN_AUTO_DROP_MS;
      if (!this.valid(this.current)) this.dead = true;
    }
    this.canHold = false;
    return true;
  }

  ghostY() {
    let test = { ...this.current };
    while (this.valid({ ...test, y: test.y - 1 })) test.y -= 1;
    return test.y;
  }

  hardDrop() {
    if (this.dead) return null;
    this.current.y = this.ghostY();
    return this.lock();
  }


  updateSpawnAutoDrop(dt) {
    if (this.dead || !this.current || this.spawnAutoDropMs <= 0) return null;
    this.spawnAutoDropMs -= dt;
    if (this.spawnAutoDropMs > 0) return null;
    // TETR.IO-like visibility: spawn appears briefly in the hidden display area,
    // then drops one row almost immediately so it does not feel stuck above the field.
    this.move(0, -1, false);
    return null;
  }

  tickGravity() {
    if (this.dead) return null;
    // In real TETR.IO/Jstris-like handling, touching the stack does not lock instantly.
    // The lock timer gives time for T-spins, tucks, wall kicks, and all-spins.
    if (!this.move(0, -1, false)) return null;
    return null;
  }

  grounded() {
    if (!this.current || this.dead) return false;
    return !this.valid({ ...this.current, y: this.current.y - 1 });
  }

  resetLockDelayIfGrounded() {
    if (!this.grounded()) {
      this.lockAcc = 0;
      return;
    }
    if (this.lockResets < MAX_LOCK_RESETS) {
      this.lockAcc = 0;
      this.lockResets += 1;
    }
  }

  updateLockDelay(dt) {
    if (this.dead || !this.current) return null;
    if (!this.grounded()) {
      this.lockAcc = 0;
      return null;
    }
    this.lockAcc += dt;
    if (this.lockAcc >= this.lockDelayMs) return this.lock();
    return null;
  }

  lock() {
    for (const [x, y] of blocks(this.current.piece, this.current.x, this.current.y, this.current.rot)) {
      if (y >= 0 && y < H && x >= 0 && x < W) this.board[y][x] = this.current.piece;
    }
    const tspin = this.detectTSpin();

    if (this.current?.piece === 'T') {
      console.log('[T DEBUG before clear]', {
        x: this.current.x,
        y: this.current.y,
        rot: this.current.rot,
        lastMoveWasRotate: this.current.lastMoveWasRotate,
        lastKick: this.current.lastKick,
        cells: blocks(this.current.piece, this.current.x, this.current.y, this.current.rot),
        tspin,
        boardText: this.debugBoardText(),
      });
    }

    const cleared = this.clearLines();
    const attack = this.computeAttack(cleared, tspin);
    this.updateClearStatus(cleared, tspin, attack);
    
    if (this.current?.piece === 'T') {
      console.log('[T DEBUG result]', {
        cleared,
        tspin,
        attack,
        clearStatus: this.lastClearStatus,
      });
    }
    
    this.resolveOwnGarbageAfterLock(cleared);
    this.lastAttack = attack;
    this.piecesPlaced++;
    this.lockAcc = 0;
    this.lockResets = 0;
    this.enforceTopOutLimit();
    if (!this.dead) this.spawn();
    return { cleared, tspin, attack };
  }


  wouldCurrentLockClearLines() {
    if (!this.current) return 0;
    const test = this.board.map(row => [...row]);
    for (const [x, y] of blocks(this.current.piece, this.current.x, this.current.y, this.current.rot)) {
      if (y >= 0 && y < H && x >= 0 && x < W) test[y][x] = this.current.piece;
    }
    let cleared = 0;
    for (let y = 0; y < H; y += 1) {
      if (test[y].every(Boolean)) cleared += 1;
    }
    return cleared;
  }

  detectTSpin() {
    // T-Mini mode: this follows the ordinary 3-corner T-Spin rule plus the
    // front-corner downgrade. It intentionally does NOT use the more generous
    // T-Mini+ / T-Spin+ immobile-style detection.
    if (this.current.piece !== 'T' || !this.current.lastMoveWasRotate) return null;

    const cx = this.current.x + 1;
    const cy = this.current.y + 1;
    const cornerMap = {
      nw: [cx - 1, cy + 1],
      ne: [cx + 1, cy + 1],
      sw: [cx - 1, cy - 1],
      se: [cx + 1, cy - 1],
    };

    const occupiedCorner = ([x, y]) => (x < 0 || x >= W || y < 0 || y >= H || !!this.board[y][x]);
    const occupied = Object.fromEntries(Object.entries(cornerMap).map(([key, cell]) => [key, occupiedCorner(cell)]));
    const occupiedCount = Object.values(occupied).filter(Boolean).length;
    if (occupiedCount < 3) return null;

    const frontByRot = {
      0: ['nw', 'ne'], // T nub faces upward
      1: ['ne', 'se'], // T nub faces right
      2: ['sw', 'se'], // T nub faces downward
      3: ['nw', 'sw'], // T nub faces left
    };
    const frontKeys = frontByRot[((this.current.rot % 4) + 4) % 4];
    const frontOccupied = frontKeys.filter(key => occupied[key]).length;

    // Guideline-style exception: the final SRS T kick used for TST/Fin upgrades
    // the result to a full T-Spin even if the final front-corner check would call it Mini.
    // This remains conservative: no immobile/T-Spin+ detection is added.
    const kick = this.current.lastKick;
    const usedSrsExceptionKick = !!kick && !kick.is180 && kick.index === 4;
    const mini = frontOccupied < 2 && !usedSrsExceptionKick;

    return {
      type: mini ? 'mini' : 'full',
      mini,
      frontOccupied,
      occupiedCount,
      usedSrsExceptionKick,
      lastKick: kick || null,
    };
  }

  clearLines() {
    let cleared = 0;
    const kept = [];
    for (let y = 0; y < H; y++) {
      if (this.board[y].every(Boolean)) cleared++;
      else kept.push(this.board[y]);
    }
    while (kept.length < H) kept.push(Array(W).fill(null));
    this.board = kept;
    if (cleared > 0) this.combo += 1;
    else this.combo = -1;
    return cleared;
  }

  computeAttack(lines, tspin) {
    const combo = Math.max(0, Math.min(20, this.combo));
    const difficult = (!!tspin && lines > 0) || lines === 4;
    const prevB2B = this.b2bCount || 0;
    const type = getAttackType(lines, tspin, prevB2B);
    let attack = lookupAttack(type, combo);

    if (difficult) {
      this.b2bCount = prevB2B + 1;
      this.b2b = this.b2bCount > 1;
    } else if (lines > 0) {
      this.b2b = false;
      this.b2bCount = 0;
    }

    if (this.isAllClear()) attack += 10;
    return attack;
  }

  updateClearStatus(lines, tspin, attack = 0) {
    const tags = [];

    // 三個群組：
    // 1. 消除類型：SINGLE / DOUBLE / TRIPLE / QUAD / T-SPIN...
    // 2. B2B
    // 3. COMBO
    // ALL CLEAR 不放在這個 HUD，避免跟主要消除狀態混在一起。
    const lineLabel = getClearLabel(lines, tspin);
    if (lineLabel) {
      const isTspinClear = !!tspin || lineLabel.includes('T-SPIN');
      tags.push({ type: isTspinClear ? 'tspin' : 'clear', group: 'clear', text: lineLabel });
    }

    // B2B 是獨立群組，可與 T-SPIN / QUAD / COMBO 同時出現。
    if (this.b2b && lines > 0) tags.push({ type: 'b2b', group: 'b2b', text: 'B2B' });

    // combo -1 / 0 不顯示；從 combo 1 開始顯示。
    if (this.combo > 0) tags.push({ type: 'combo', group: 'combo', text: `COMBO ${this.combo}` });

    // 最多剛好三個群組，順序固定：消除狀態 → B2B → COMBO。
    this.lastClearStatus = tags.slice(0, 3);
  }

  isAllClear() {
    return this.board.every(row => row.every(cell => !cell));
  }

  receiveAttack(lines) {
    const amount = Math.max(0, Math.floor(Number(lines) || 0));
    if (amount <= 0) return;
    // Incoming garbage is appended as a separate packet. It must NOT cancel the
    // defender's existing queue. Only the defender's own outgoing attack can
    // cancel their own pending garbage.
    if (!this.pendingGarbageQueue) this.pendingGarbageQueue = [];
    this.pendingGarbageQueue.push(amount);
    this.syncPendingGarbageTotal();
  }

  sendAttackTo(target, attack) {
    let outgoing = Math.max(0, Math.floor(Number(attack) || 0));
    if (outgoing > 0) outgoing = this.cancelOwnGarbage(outgoing);
    if (outgoing > 0) target.receiveAttack(outgoing);
  }

  cancelOwnGarbage(amount) {
    if (!this.pendingGarbageQueue) this.pendingGarbageQueue = [];
    let remaining = amount;
    while (remaining > 0 && this.pendingGarbageQueue.length > 0) {
      const first = this.pendingGarbageQueue[0];
      const cancel = Math.min(first, remaining);
      remaining -= cancel;
      const rest = first - cancel;
      if (rest > 0) this.pendingGarbageQueue[0] = rest;
      else this.pendingGarbageQueue.shift();
    }
    this.syncPendingGarbageTotal();
    return remaining;
  }

  syncPendingGarbageTotal() {
    this.pendingGarbage = (this.pendingGarbageQueue || []).reduce((a, b) => a + b, 0);
  }

  resolveOwnGarbageAfterLock(cleared) {
    if (cleared === 0 && this.pendingGarbage > 0) {
      this.applyQueuedGarbage(8);
    }
  }

  applyQueuedGarbage(maxLines = 8) {
    if (!this.pendingGarbageQueue) this.pendingGarbageQueue = [];
    let remaining = Math.max(0, Math.floor(maxLines));
    while (remaining > 0 && this.pendingGarbageQueue.length > 0 && !this.dead) {
      const packet = this.pendingGarbageQueue[0];
      const take = Math.min(packet, remaining);
      this.applyGarbage(take);
      remaining -= take;
      const rest = packet - take;
      if (rest > 0) this.pendingGarbageQueue[0] = rest;
      else this.pendingGarbageQueue.shift();
    }
    this.syncPendingGarbageTotal();
  }

  applyGarbage(count) {
    // Board index 0 is the bottom row. Garbage rises from the bottom.
    // Death is checked by matrix ceiling/spawn blockage, not by cancelling the
    // opponent's pending queue.
    let hole = Math.floor(Math.random() * W);
    for (let i = 0; i < count; i++) {
      const popped = this.board.pop();
      if (popped && popped.some(Boolean)) this.dead = true;
      const row = Array(W).fill('G');
      row[hole] = null;
      this.board.unshift(row);
      if (Math.random() < 0.28) hole = Math.floor(Math.random() * W);
    }
    this.enforceTopOutLimit();
  }

  spawnCells(piece = null) {
    const p = piece || (this.current ? this.current.piece : this.queue[0]);
    return blocks(p, SPAWN.x, SPAWN.y, 0);
  }

  isSpawnBlocked(piece = null) {
    for (const [x, y] of this.spawnCells(piece)) {
      if (x < 0 || x >= W || y < 0 || y >= H) return true;
      if (this.board[y][x]) return true;
    }
    return false;
  }

  spawnDanger() {
    let highest = -1;
    for (let y = 0; y < H; y++) {
      if (this.board[y].some(Boolean)) highest = y;
    }
    // 提早一點提醒：堆疊接近可視區頂端最後 2 行，或即將吃垃圾時顯示出生區危險提示。
    return this.pendingGarbage > 0 || highest >= 13 || this.isSpawnBlocked(this.queue[0]) || this.reachedMatrixCeiling();
  }


  reachedMatrixCeiling() {
    return this.board[H - 1] && this.board[H - 1].some(Boolean);
  }

  enforceTopOutLimit() {
    // 40×10 matrix 的最高 row 是 39。若堆疊或垃圾已經碰到最高列，
    // 代表超出最大上限空間，直接 TOP OUT。
    if (this.reachedMatrixCeiling()) this.dead = true;
  }

  forcePlacement(action = {}) {
    const cloneCurrent = (current) => current ? {
      ...current,
      lastKick: current.lastKick ? { ...current.lastKick } : null,
    } : null;
    const before = {
      current: cloneCurrent(this.current),
      hold: this.hold,
      canHold: this.canHold,
      board: this.board.map(row => [...row]),
      queue: [...this.queue],
      combo: this.combo,
      b2b: this.b2b,
      b2bCount: this.b2bCount,
      pendingGarbage: this.pendingGarbage,
      pendingGarbageQueue: [...(this.pendingGarbageQueue || [])],
      lastAttack: this.lastAttack,
      totalAttack: this.totalAttack,
      lastClearStatus: [...(this.lastClearStatus || [])],
      lockAcc: this.lockAcc,
      lockResets: this.lockResets,
      spawnAutoDropMs: this.spawnAutoDropMs,
      dead: this.dead,
      piecesPlaced: this.piecesPlaced,
    };
    const fail = () => {
      this.current = cloneCurrent(before.current);
      this.hold = before.hold;
      this.canHold = before.canHold;
      this.board = before.board.map(row => [...row]);
      this.queue = [...before.queue];
      this.combo = before.combo;
      this.b2b = before.b2b;
      this.b2bCount = before.b2bCount;
      this.pendingGarbage = before.pendingGarbage;
      this.pendingGarbageQueue = [...before.pendingGarbageQueue];
      this.lastAttack = before.lastAttack;
      this.totalAttack = before.totalAttack;
      this.lastClearStatus = [...before.lastClearStatus];
      this.lockAcc = before.lockAcc;
      this.lockResets = before.lockResets;
      this.spawnAutoDropMs = before.spawnAutoDropMs;
      this.dead = before.dead;
      this.piecesPlaced = before.piecesPlaced;
      return null;
    };
    const {
      hold = false,
      rotation = 0,
      x = 3,
      y = null,
      source = '',
    } = action;

    if (hold) this.holdPiece();
    if (this.dead) return fail();

    this.current.rot = rotation % 4;
    this.current.x = x;
    this.current.y = Number.isFinite(y) ? y : SPAWN.y;

    if (!this.valid(this.current)) return fail();
    if (source === 'cold-clear' && Number.isFinite(y) && this.valid({ ...this.current, y: this.current.y - 1 })) {
      return fail();
    }

    if (source === 'cold-clear' && this.current.piece === 'T') {
      this.current.lastMoveWasRotate = true;
      this.current.lastKick = {
        from: 0,
        to: this.current.rot,
        index: 4,
        dx: 0,
        dy: 0,
        is180: false,
        virtual: true,
        source: 'cold-clear',
      };
    }

    if (source === 'cold-clear' && Number.isFinite(y)) {
      const result = this.lock();
      return result === null ? fail() : result;
    }

    const result = this.hardDrop();
    return result === null ? fail() : result;
  }
}


const ATTACK_TABLE = {
  single:             [0,0,1,1,1,1,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3],
  double:             [1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,6],
  triple:             [2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12],
  quad:               [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
  tspin_mini_single:  [0,0,1,1,1,1,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3],
  tspin_mini_double:  [1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,6],
  tspin_single:       [2,2,3,3,4,4,5,5,6,6,7,8,8,9,9,10,10,11,11,12,12],
  tspin_double:       [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
  tspin_triple:       [6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36],
  b2b1_quad:          [5,6,7,8,10,11,12,13,14,15,16,17,18,20,21,22,23,25,26,28,30],
  b2b1_tspin_mini_single: [1,1,1,2,2,2,3,3,4,4,4,4,4,4,4,5,5,5,5,5,6],
  b2b1_tspin_mini_double: [2,2,2,3,3,3,4,4,4,5,5,5,5,6,6,6,7,7,8,8,9],
  b2b1_tspin_single:  [3,3,4,5,6,6,7,8,9,9,10,11,12,12,13,14,15,15,16,17,18],
  b2b1_tspin_double:  [5,6,7,8,10,11,12,13,14,15,16,17,18,20,21,22,23,25,26,28,30],
  b2b1_tspin_triple:  [7,8,10,12,14,15,16,18,20,21,22,24,25,27,28,30,31,33,34,36,38],
  b2b2_quad:          [6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36],
  b2b2_tspin_mini_single: [2,2,2,3,3,3,4,4,5,5,5,5,6,6,6,7,7,8,8,9,9],
  b2b2_tspin_mini_double: [3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13],
  b2b2_tspin_single:  [4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
  b2b2_tspin_double:  [6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36],
  b2b2_tspin_triple:  [8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48],
  b2b3_quad:          [7,8,10,12,14,16,17,19,21,22,24,26,28,29,31,33,35,36,38,40,42],
  b2b3_tspin_mini_single: [3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13],
  b2b3_tspin_mini_double: [4,5,5,6,7,7,8,9,10,10,11,12,13,13,14,15,16,16,17,18,19],
  b2b3_tspin_single:  [5,6,7,8,10,11,12,13,14,15,16,17,18,20,21,22,23,25,26,28,30],
  b2b3_tspin_double:  [7,8,10,12,14,16,17,19,21,22,24,26,28,29,31,33,35,36,38,40,42],
  b2b3_tspin_triple:  [9,11,13,15,18,20,22,24,26,27,29,31,33,36,38,40,42,44,47,49,51],
  b2b4_quad:          [8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,46,48,50],
  b2b4_tspin_mini_single: [4,4,5,6,6,7,8,8,9,10,10,11,12,12,13,14,14,15,16,16,17],
  b2b4_tspin_mini_double: [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],
  b2b4_tspin_single:  [6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31,33,34,36],
  b2b4_tspin_double:  [8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,46,48,50],
  b2b4_tspin_triple:  [10,11,13,15,18,20,22,24,26,28,30,32,34,36,38,40,42,44,47,49,51]
};

function getClearLabel(lines, tspin) {
  if (lines <= 0) return '';
  const lineWord = lines === 1 ? 'SINGLE' : lines === 2 ? 'DOUBLE' : lines === 3 ? 'TRIPLE' : lines === 4 ? 'QUAD' : `${lines} LINE`;
  if (!tspin) return lineWord;
  if (tspin.mini) return `T-SPIN MINI ${lineWord}`;
  return `T-SPIN ${lineWord}`;
}

function getAttackType(lines, tspin, prevB2B) {
  if (lines <= 0) return 'none';
  let base = 'none';
  if (tspin) {
    if (tspin.mini && lines === 1) base = 'tspin_mini_single';
    else if (tspin.mini && lines === 2) base = 'tspin_mini_double';
    else if (lines === 1) base = 'tspin_single';
    else if (lines === 2) base = 'tspin_double';
    else if (lines === 3) base = 'tspin_triple';
  } else {
    base = lines === 1 ? 'single' : lines === 2 ? 'double' : lines === 3 ? 'triple' : lines === 4 ? 'quad' : 'none';
  }
  const difficult = !!tspin || lines === 4;
  if (!difficult || prevB2B <= 0 || base === 'none') return base;
  const level = prevB2B >= 24 ? 4 : prevB2B >= 8 ? 3 : prevB2B >= 3 ? 2 : 1;
  return `b2b${level}_${base}`;
}

function lookupAttack(type, combo) {
  if (!type || type === 'none') return 0;
  const row = ATTACK_TABLE[type] || ATTACK_TABLE[type.replace(/^b2b\d_/, '')];
  if (!row) return 0;
  return row[Math.max(0, Math.min(20, combo))] ?? row[row.length - 1] ?? 0;
}
