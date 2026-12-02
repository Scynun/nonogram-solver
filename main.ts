// Nonogram solver: exact line solving by forward/backward DP over block placements,
// iterated to a fixed point, then probing (each unknown cell tried both ways), then
// deterministic depth-first search branching on whole line placements (the line with
// the fewest consistent placements first), with a work budget counted in operations
// (never wall time) shared across the set, so two runs are byte-identical.
// Plain JavaScript in a .ts file (Node 22 strips types; this file uses no
// TypeScript syntax at all).
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR, default /input; writes
// MAKEFUN_OUTPUT_DIR, default /output; one solution.txt per instance id.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget (operations, deterministic). Calibrated so a full set stays well
// inside the 60 s wall even on a slower machine; a puzzle that exhausts its own
// cap yields its line-solved partial grid (valid format, scores 0).
const MAX_LINE_SOLVES_TOTAL = 700000;
const MAX_PROBE_SOLVES_PER_PUZZLE = 70000;
const MAX_DFS_SOLVES_PER_PUZZLE = 220000;
const MAX_NODES_PER_PUZZLE = 200000;
// Branching: a line is branched on by placements only while it has few of them.
const PLACEMENT_COUNT_CAP = 129; // counting stops above this
const PLACEMENT_BRANCH_MAX = 64; // branch on placements only if count <= this
const PLACEMENT_ENUM_CAP = 128;

// ---- scratch buffers, reused (line length never exceeds ~128 in this contest) ----
const MAXL = 128;
const SZ = MAXL + 2;
const pref = new Uint8Array(SZ * SZ);
const suff = new Uint8Array(SZ * SZ);
const cnt = new Uint32Array(SZ * SZ);
const emptyBefore = new Int32Array(SZ);
const filledBefore = new Int32Array(SZ);
const canFill = new Uint8Array(MAXL);
const canEmpty = new Uint8Array(MAXL);
// Propagation scratch, reused (propagate is never re-entered).
const propRowDirty = new Uint8Array(MAXL);
const propColDirty = new Uint8Array(MAXL);
const propRowBuf = new Int8Array(MAXL);
const propRowOut = new Int8Array(MAXL);
const propColBuf = new Int8Array(MAXL);
const propColOut = new Int8Array(MAXL);

/**
 * Solve one line exactly: `line` (length L, values UNKNOWN/FILLED/EMPTY) against
 * `clue` (block lengths). Writes every cell forced in all consistent placements
 * into `out` (UNKNOWN where not forced). Returns false on contradiction.
 */
function solveLine(line, L, clue, out) {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 1;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  // pref[j][i]: first j blocks fit inside [0, i).
  for (let i = 0; i <= L; i++) pref[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    pref[base] = 0; // j blocks never fit in an empty prefix
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (pref[base + i - 1] === 1 && line[i - 1] !== FILLED) v = 1;
      if (v === 0) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v = pref[s];
          else if (s >= 1 && line[s - 1] !== FILLED && pref[prev + s - 1] === 1) v = 1;
        }
      }
      pref[base + i] = v;
    }
  }
  if (pref[k * W1 + L] !== 1) return false;
  // suff[j][i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) suff[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    suff[base + L] = 0; // blocks remain: they never fit in an empty suffix
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED && suff[base + i + 1] === 1) v = 1;
      if (v === 0) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v = suff[k * W2 + e];
          else if (e < L && line[e] !== FILLED && suff[next + e + 1] === 1) v = 1;
        }
      }
      suff[base + i] = v;
    }
  }
  // A cell may be empty iff some split (j blocks before it, rest after it) fits.
  for (let c = 0; c < L; c++) {
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W1 + c] === 1 && suff[j * W2 + c + 1] === 1) { e = 1; break; }
    }
    canEmpty[c] = e;
  }
  // A cell may be filled iff some block covers it in a fitting placement.
  for (let c = 0; c < L; c++) canFill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = pref[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && pref[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = suff[k * W2 + e] === 1;
      else right = e < L && line[e] !== FILLED && suff[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    if (line[c] === UNKNOWN) out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    else if (line[c] === FILLED && !f) return false;
    else if (line[c] === EMPTY && !e) return false;
    else out[c] = line[c];
  }
  return true;
}

/**
 * Count consistent placements of a line, capped at cap+1 (to avoid overflow).
 * Reads emptyBefore/filledBefore, which the caller fills for this line first.
 */
function countPlacements(line, L, clue, cap) {
  const k = clue.length;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0; // j blocks never fit in an empty prefix
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
        let add = 0;
        if (j === 1) add = cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[prev + s - 1];
        v += add;
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W1 + L];
}

/**
 * Enumerate every placement of a line's blocks consistent with its known cells
 * (up to `cap` of them), in deterministic order. Each placement is an Int8Array
 * of FILLED/EMPTY covering the whole line. Returns false if there are none.
 */
function enumPlacements(line, L, clue, cap, out) {
  const k = clue.length;
  const placed = [];
  const pat = new Int8Array(L);
  let stopped = false;
  const rec = (j, pos) => {
    if (stopped) return;
    if (j === k) {
      // Cells from the separator after the last block on must hold no FILLED.
      for (let i = pos - 1; i < L; i++) if (i >= 0 && line[i] === FILLED) return;
      pat.fill(EMPTY);
      for (let t = 0; t < placed.length; t++) {
        const s = placed[t][0];
        const len = placed[t][1];
        for (let i = s; i < s + len; i++) pat[i] = FILLED;
      }
      out.push(pat.slice());
      if (out.length >= cap) stopped = true;
      return;
    }
    // Separator cell before this block (pos-1) must not be filled.
    if (j > 0 && line[pos - 1] === FILLED) return;
    const len = clue[j];
    let minRest = 0;
    for (let t = j + 1; t < k; t++) minRest += clue[t] + 1;
    const maxS = L - len - minRest;
    for (let s = pos; s <= maxS; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) { ok = false; break; }
      }
      if (!ok) break; // a later start still covers that filled cell as empty
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (j < k - 1 && (s + len >= L || line[s + len] === FILLED)) continue;
      placed.push([s, len]);
      rec(j + 1, s + len + 1);
      placed.pop();
      if (stopped) return;
    }
  };
  rec(0, 0);
  return out.length > 0;
}

// ---- puzzle ----

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    W, H,
    rows: lines.slice(1, 1 + H).map(clue),
    cols: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

function verifyGrid(puz, grid) {
  const { W, H, rows, cols } = puz;
  const lineClue = (get, n) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue((x) => grid[y * W + x], W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(lineClue((y) => grid[y * W + x], H), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---- propagation ----

/**
 * Line-solve to a fixed point, starting from the dirty lines given (1 = dirty).
 * rowDirty/colDirty are reused scratch, fully consumed here (all zero on return,
 * except the caller keeps no state in them). Returns 'solved' | 'stuck' |
 * 'contradiction' | 'budget'. Mutates grid in place.
 */
function propagate(puz, grid, budget, rowDirty, colDirty) {
  const { W, H, rows, cols } = puz;
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        propRowBuf[x] = grid[y * W + x];
        if (propRowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++budget.lineSolves > budget.maxLineSolves) return 'budget';
      if (!solveLine(propRowBuf, W, rows[y], propRowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (propRowOut[x] !== propRowBuf[x]) {
          grid[y * W + x] = propRowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        propColBuf[y] = grid[y * W + x];
        if (propColBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++budget.lineSolves > budget.maxLineSolves) return 'budget';
      if (!solveLine(propColBuf, H, cols[x], propColOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (propColOut[y] !== propColBuf[y]) {
          grid[y * W + x] = propColOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
}

function allDirty(puz) {
  const rd = new Uint8Array(puz.H).fill(1);
  const cd = new Uint8Array(puz.W).fill(1);
  return [rd, cd];
}

function cellDirty(puz, y, x) {
  const rd = new Uint8Array(puz.H);
  const cd = new Uint8Array(puz.W);
  rd[y] = 1;
  cd[x] = 1;
  return [rd, cd];
}

// ---- probing ----

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty (each trial propagated from that cell only); a value
 * that contradicts is ruled out, the cells both trials agree on are set, until
 * a full pass moves nothing. Returns 'solved' | 'stuck' | 'contradiction' |
 * 'budget'. Runs within its own solve cap (budget.maxLineSolves is set by the
 * caller for this phase).
 */
function probe(puz, grid, budget) {
  const { W, H } = puz;
  const [rd, cd] = allDirty(puz);
  let st = propagate(puz, grid, budget, rd, cd);
  if (st !== 'stuck') return st;
  for (let pass = 0; pass < 200; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.lineSolves > budget.maxLineSolves) return 'budget';
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = grid.slice();
      gF[cell] = FILLED;
      const [rdF, cdF] = cellDirty(puz, y, x);
      const stF = propagate(puz, gF, budget, rdF, cdF);
      if (stF === 'solved') {
        grid.set(gF);
        return 'solved';
      }
      if (stF === 'budget') return 'budget';
      const gE = grid.slice();
      gE[cell] = EMPTY;
      const [rdE, cdE] = cellDirty(puz, y, x);
      const stE = propagate(puz, gE, budget, rdE, cdE);
      if (stE === 'solved') {
        grid.set(gE);
        return 'solved';
      }
      if (stE === 'budget') return 'budget';
      if (stF === 'contradiction' && stE === 'contradiction') return 'contradiction';
      if (stF === 'contradiction') {
        grid.set(gE);
        moved = true;
      } else if (stE === 'contradiction') {
        grid.set(gF);
        moved = true;
      } else {
        let ch = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            ch = true;
          }
        }
        if (ch) {
          moved = true;
          const [rd2, cd2] = allDirty(puz);
          const st2 = propagate(puz, grid, budget, rd2, cd2);
          if (st2 !== 'stuck') return st2;
        }
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---- search ----

/** Pick the branch: the line with the fewest consistent placements (>1). */
function chooseBranch(puz, grid) {
  const { W, H, rows, cols } = puz;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best = null; // {isRow, idx, count}
  let bestUnk = Infinity;
  let bestCell = -1;
  const consider = (isRow, idx, clue, L, get) => {
    let unk = 0;
    let first = -1;
    for (let i = 0; i < L; i++) {
      lineBuf[i] = get(i);
      if (lineBuf[i] === UNKNOWN) {
        unk++;
        if (first < 0) first = i;
      }
    }
    if (unk === 0) return;
    if (unk < bestUnk) {
      bestUnk = unk;
      bestCell = isRow ? idx * W + first : first * W + idx;
    }
    // Only lines with few unknowns can have few placements; skip counting
    // the hopeless ones (their count is astronomically large anyway).
    if (unk > 14) return;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (lineBuf[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (lineBuf[i] === FILLED ? 1 : 0);
    }
    const n = countPlacements(lineBuf, L, clue, PLACEMENT_COUNT_CAP);
    if (n > 1 && (!best || n < best.count)) best = { isRow, idx, count: n };
  };
  for (let y = 0; y < H; y++) consider(true, y, rows[y], W, (x) => grid[y * W + x]);
  for (let x = 0; x < W; x++) consider(false, x, cols[x], H, (y) => grid[y * W + x]);
  if (best && best.count <= PLACEMENT_BRANCH_MAX) {
    const L = best.isRow ? W : H;
    const clue = best.isRow ? rows[best.idx] : cols[best.idx];
    for (let i = 0; i < L; i++) {
      lineBuf[i] = best.isRow ? grid[best.idx * W + i] : grid[i * W + best.idx];
    }
    const placements = [];
    if (enumPlacements(lineBuf, L, clue, PLACEMENT_ENUM_CAP, placements)) {
      return { placements, isRow: best.isRow, idx: best.idx };
    }
  }
  return { cell: bestCell };
}

// DFS node entered with an already dirty-marked grid: propagate from there.
function dfsFrom(puz, grid, budget, rd, cd) {
  const st = propagate(puz, grid, budget, rd, cd);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  if (++budget.nodes > budget.maxNodes) return null;
  const ch = chooseBranch(puz, grid);
  if (ch.cell !== undefined && ch.cell < 0) return null;
  if (ch.placements) {
    for (const pat of ch.placements) {
      const g2 = grid.slice();
      const [rd2, cd2] = [new Uint8Array(puz.H), new Uint8Array(puz.W)];
      if (ch.isRow) {
        for (let xx = 0; xx < puz.W; xx++) {
          if (g2[ch.idx * puz.W + xx] !== pat[xx]) {
            g2[ch.idx * puz.W + xx] = pat[xx];
            cd2[xx] = 1;
          }
        }
      } else {
        for (let yy = 0; yy < puz.H; yy++) {
          if (g2[yy * puz.W + ch.idx] !== pat[yy]) {
            g2[yy * puz.W + ch.idx] = pat[yy];
            rd2[yy] = 1;
          }
        }
      }
      const r = dfsFrom(puz, g2, budget, rd2, cd2);
      if (r) return r;
      if (budget.lineSolves > budget.maxLineSolves || budget.nodes > budget.maxNodes) return null;
    }
    return null;
  }
  const y = (ch.cell / puz.W) | 0;
  const x = ch.cell % puz.W;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[ch.cell] = v;
    const [rd2, cd2] = cellDirty(puz, y, x);
    const r = dfsFrom(puz, g2, budget, rd2, cd2);
    if (r) return r;
    if (budget.lineSolves > budget.maxLineSolves || budget.nodes > budget.maxNodes) return null;
  }
  return null;
}

/** Solve one puzzle. Returns {grid, solved}. grid always has valid-format cells. */
function solvePuzzle(puz, budget) {
  const grid = new Int8Array(puz.W * puz.H);
  const startSolves = budget.lineSolves;
  const [rd, cd] = allDirty(puz);
  let st = propagate(puz, grid, budget, rd, cd);
  const fallback = grid.slice();
  if (st === 'solved') return { grid, solved: true };
  if (st === 'stuck') {
    // Probing phase, capped so the search keeps most of the puzzle budget.
    const savedMax = budget.maxLineSolves;
    budget.maxLineSolves = Math.min(
      budget.globalMaxLineSolves,
      startSolves + MAX_PROBE_SOLVES_PER_PUZZLE + MAX_DFS_SOLVES_PER_PUZZLE,
    );
    const probeCap = budget.lineSolves + MAX_PROBE_SOLVES_PER_PUZZLE;
    const savedProbeMax = budget.maxLineSolves;
    budget.maxLineSolves = Math.min(savedMax, probeCap, budget.globalMaxLineSolves);
    st = probe(puz, grid, budget);
    budget.maxLineSolves = savedProbeMax;
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction') return { grid: fallback, solved: false };
    // Search phase.
    const startNodes = budget.nodes;
    budget.maxLineSolves = Math.min(
      budget.globalMaxLineSolves,
      startSolves + MAX_PROBE_SOLVES_PER_PUZZLE + MAX_DFS_SOLVES_PER_PUZZLE,
    );
    budget.maxNodes = startNodes + MAX_NODES_PER_PUZZLE;
    const r = dfsFrom(puz, grid, budget, new Uint8Array(puz.H), new Uint8Array(puz.W));
    budget.maxLineSolves = savedMax;
    budget.maxNodes = Number.MAX_SAFE_INTEGER;
    if (r) return { grid: r, solved: true };
    return { grid: fallback, solved: false };
  }
  return { grid: fallback, solved: false };
}

function gridText(puz, grid) {
  const lines = [];
  for (let y = 0; y < puz.H; y++) {
    let s = '';
    for (let x = 0; x < puz.W; x++) s += grid[y * puz.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---- main ----

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const budget = {
  lineSolves: 0,
  nodes: 0,
  maxLineSolves: MAX_LINE_SOLVES_TOTAL,
  globalMaxLineSolves: MAX_LINE_SOLVES_TOTAL,
  maxNodes: Number.MAX_SAFE_INTEGER,
};

for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puz, budget);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
  // No break on budget exhaustion: every remaining instance still gets its
  // (fallback) solution.txt above, so all 10 are always answered in format.
}
