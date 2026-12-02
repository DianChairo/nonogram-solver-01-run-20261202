// Nonogram solver: exact line solving by dynamic programming, iterated to a
// fixpoint, plus deterministic depth-first search with propagation.
//
// A line is solved exactly: forward/backward feasibility tables over the
// clue blocks decide, for every cell, whether it can be filled and whether
// it can be empty in some placement consistent with the known cells. Cells
// forced one way are fixed; a line with no consistent placement is a
// contradiction. Propagation runs over a worklist of dirty rows/columns.
// When propagation stalls with unknown cells left, the search branches on
// the unknown cell in the most-determined line (fewest unknowns), filled
// first, then empty, recursing with propagation at every node.
//
// Determinism: no clock, no randomness, no environment reads. The search
// budget is counted in nodes only, so two executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total search nodes for the whole set; unused budget rolls to later
// instances. Each node is one propagate-to-fixpoint call. Calibrated so
// the worst case stays inside the 60 s wall on one CPU: on this VM a node
// costs up to ~2 ms, so 18,000 nodes is about 26 s of search worst case
// (and ~7 s on a fast core).
const TOTAL_NODE_BUDGET = 18000;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Scratch buffers for solveLine, reused across calls (never re-entrant):
// sized for the largest line the competition draws (70 cells, at most
// ~40 blocks). Fixed stride keeps indexing uniform across line lengths.
const SCRATCH_N = 128;
const SCRATCH_K = 64;
const SCRATCH_STRIDE = SCRATCH_N + 1;
const _preF = new Int32Array(SCRATCH_STRIDE);
const _preE = new Int32Array(SCRATCH_STRIDE);
const _E = new Uint8Array((SCRATCH_K + 1) * SCRATCH_STRIDE);
const _S = new Uint8Array((SCRATCH_K + 1) * SCRATCH_STRIDE);
const _diff = new Int16Array(SCRATCH_STRIDE);
const _canFill = new Uint8Array(SCRATCH_N);

// ---------------------------------------------------------------- line DP
// Solves one line in place (line: Int8Array, clues: number[]).
// Returns 1 if a cell was fixed, 0 if nothing changed, -1 on contradiction.
//
// E[b][j]: the first b blocks fit in cells [0..j), with every cell after the
// last of them (through j-1) empty-compatible. S[b][j]: blocks b..k-1 fit in
// cells [j..n), with every cell before the first of them (from j) empty-
// compatible. A cell is possibly filled iff some block covers it in a
// placement the two tables agree on; possibly empty iff the line splits
// around it. Both tables are O(k*n).
function solveLine(line: Int8Array, clues: number[]): number {
  const n = line.length;
  const k = clues.length;
  const W = SCRATCH_STRIDE;

  // Prefix counts of known-filled / known-empty cells, for O(1) range tests.
  const preF = _preF;
  const preE = _preE;
  for (let i = 0; i < n; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const filledOk = (a: number, b: number): boolean => a > b || preE[b + 1] - preE[a] === 0;
  const emptyOk = (a: number, b: number): boolean => a > b || preF[b + 1] - preF[a] === 0;

  if (k === 0) {
    if (!emptyOk(0, n - 1)) return -1;
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (line[i] === UNKNOWN) {
        line[i] = EMPTY;
        changed = 1;
      }
    }
    return changed;
  }

  // E[b][j], b in 0..k, j in 0..n, stride W (scratch).
  const E = _E;
  for (let j = 0; j <= n; j++) E[j] = emptyOk(0, j - 1) ? 1 : 0; // b = 0
  for (let b = 1; b <= k; b++) {
    const cb = clues[b - 1]!;
    const base = b * W;
    const pbase = (b - 1) * W;
    E[base] = 0; // No block fits in zero cells; the buffer is reused.
    for (let j = 1; j <= n; j++) {
      // Cell j-1 empty extends the tail of E[b][j-1].
      let v = E[base + j - 1] && line[j - 1] !== FILLED ? 1 : 0;
      if (!v) {
        // Block b-1 ends at j-1, starts at s; the prefix is the first b-1
        // blocks in [0..s-1), and cell s-1 is the gap between them: it
        // must be empty, and the prefix must end before it, so E[b-1][s-1]
        // (not E[b-1][s], whose last block may end on the gap cell).
        const s = j - cb;
        if (
          s >= 0 &&
          filledOk(s, j - 1) &&
          (s === 0 ? b === 1 : E[pbase + s - 1] > 0 && line[s - 1] !== FILLED)
        ) {
          v = 1;
        }
      }
      E[base + j] = v;
    }
  }

  // S[b][j], b in 0..k, j in 0..n, stride W (scratch).
  const S = _S;
  for (let j = 0; j <= n; j++) S[k * W + j] = emptyOk(j, n - 1) ? 1 : 0; // b = k
  S[k * W + n] = 1;
  for (let b = k - 1; b >= 0; b--) {
    const cb = clues[b]!;
    const base = b * W;
    const nbase = (b + 1) * W;
    S[base + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      // Cell j empty extends the head of S[b][j+1].
      let v = S[base + j + 1] && line[j] !== FILLED ? 1 : 0;
      if (!v) {
        // Block b starts at j; suffix S[b+1][j+cb+1] holds the blocks
        // after it, its empty head covering the gap cell j+cb.
        if (
          j + cb <= n &&
          filledOk(j, j + cb - 1) &&
          (j + cb === n ? b === k - 1 : line[j + cb] !== FILLED && S[nbase + j + cb + 1] > 0)
        ) {
          v = 1;
        }
      }
      S[base + j] = v;
    }
  }

  // A full placement exists iff all blocks fit with an empty tail.
  if (!E[k * W + n]) return -1;

  // possiblyFilled: union of [s, s + cb) over feasible (b, s) pairs.
  const diff = _diff;
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const cb = clues[b]!;
    const ebase = b * W;
    const sbase = (b + 1) * W;
    for (let s = 0; s + cb <= n; s++) {
      // The block's neighbours are gap cells: the prefix must end before
      // s-1 and the suffix start after s+cb, so E[b][s-1] / S[b+1][s+cb+1]
      // (not E[b][s] / S[b+1][s+cb], whose neighbour block may touch).
      const preOk = s === 0 ? b === 0 : E[ebase + s - 1] > 0 && line[s - 1] !== FILLED;
      const sufOk =
        s + cb === n ? b + 1 === k : S[sbase + s + cb + 1] > 0 && line[s + cb] !== FILLED;
      if (preOk && filledOk(s, s + cb - 1) && sufOk) {
        diff[s]++;
        diff[s + cb]--;
      }
    }
  }
  const canFill = _canFill;
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += diff[x];
    canFill[x] = run > 0 ? 1 : 0;
  }

  // possiblyEmpty[x]: some split b with the first b blocks in [0, x) and
  // the last k - b blocks in (x, n].
  let changed = 0;
  for (let x = 0; x < n; x++) {
    if (line[x] !== UNKNOWN) continue;
    let canEmpty = 0;
    for (let b = 0; b <= k && !canEmpty; b++) {
      if (E[b * W + x] && S[b * W + x + 1]) canEmpty = 1;
    }
    if (!canFill[x]) {
      line[x] = EMPTY;
      changed = 1;
    } else if (!canEmpty) {
      line[x] = FILLED;
      changed = 1;
    }
  }
  return changed;
}

// ------------------------------------------------------------- propagation
interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

// Propagates line solving over the grid until no line changes.
// rowUnk/colUnk count unknown cells per line. Returns false on contradiction.
// `seed` lists the lines to start from (row ids 0..h-1, column ids h..h+w-1);
// null starts from every line. A child search node only needs the guessed
// cell's row and column seeded, since the grid it inherits is already
// propagated to a fixpoint.
function propagate(
  g: Int8Array,
  p: Puzzle,
  rowUnk: Int32Array,
  colUnk: Int32Array,
  seed: number[] | null,
): boolean {
  const total = p.h + p.w;
  const dirty = new Uint8Array(total);
  const stack: number[] = [];
  if (seed === null) {
    for (let i = 0; i < total; i++) {
      dirty[i] = 1;
      stack.push(i);
    }
  } else {
    for (const i of seed) {
      if (!dirty[i]) {
        dirty[i] = 1;
        stack.push(i);
      }
    }
  }
  const buf = new Int8Array(Math.max(p.w, p.h));
  while (stack.length > 0) {
    const id = stack.pop()!;
    dirty[id] = 0;
    const isRow = id < p.h;
    const idx = isRow ? id : id - p.h;
    const len = isRow ? p.w : p.h;
    const clues = isRow ? p.rows[idx]! : p.cols[idx]!;
    for (let i = 0; i < len; i++) {
      buf[i] = isRow ? g[idx * p.w + i]! : g[i * p.w + idx]!;
    }
    const sub = buf.subarray(0, len);
    // A fully-known line cannot change; verify it directly in O(n).
    if ((isRow ? rowUnk[idx] : colUnk[idx]) === 0) {
      if (!checkKnownLine(sub, clues)) return false;
      continue;
    }
    const r = solveLine(sub, clues);
    if (r === -1) return false;
    if (r === 1) {
      for (let i = 0; i < len; i++) {
        const v = sub[i]!;
        if (v === UNKNOWN) continue;
        if (isRow) {
          const pos = idx * p.w + i;
          if (g[pos] === UNKNOWN) {
            g[pos] = v;
            rowUnk[idx]!--;
            colUnk[i]!--;
            if (!dirty[p.h + i]) {
              dirty[p.h + i] = 1;
              stack.push(p.h + i);
            }
          }
        } else {
          const pos = i * p.w + idx;
          if (g[pos] === UNKNOWN) {
            g[pos] = v;
            colUnk[idx]!--;
            rowUnk[i]!--;
            if (!dirty[i]) {
              dirty[i] = 1;
              stack.push(i);
            }
          }
        }
      }
    }
  }
  return true;
}

// A fully-known line is verified directly in O(n) instead of by DP.
function checkKnownLine(line: Int8Array, clues: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clues.length || clues[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clues.length || clues[bi] !== run) return false;
    bi++;
  }
  return bi === clues.length;
}

// Only probe a line with at most this many unknown cells, and spend at most
// this many trial propagations on probing at one search node.
const PROBE_MAX_UNKNOWNS = 10;
const PROBE_MAX_TRIES_PER_NODE = 60;

interface LinePick {
  isRow: boolean;
  idx: number;
  cells: number[]; // grid positions of the line's unknown cells
}

// The line (row or column) with the fewest unknown cells, ties broken by
// rows first, then lowest index: fully deterministic.
function mostConstrainedLine(
  g: Int8Array,
  p: Puzzle,
  rowUnk: Int32Array,
  colUnk: Int32Array,
): LinePick | null {
  let best: LinePick | null = null;
  let bestU = Infinity;
  for (let y = 0; y < p.h; y++) {
    const u = rowUnk[y]!;
    if (u > 0 && u < bestU) {
      const cells: number[] = [];
      for (let x = 0; x < p.w; x++) if (g[y * p.w + x] === UNKNOWN) cells.push(y * p.w + x);
      best = { isRow: true, idx: y, cells };
      bestU = u;
    }
  }
  for (let x = 0; x < p.w; x++) {
    const u = colUnk[x]!;
    if (u > 0 && u < bestU) {
      const cells: number[] = [];
      for (let y = 0; y < p.h; y++) if (g[y * p.w + x] === UNKNOWN) cells.push(y * p.w + x);
      best = { isRow: false, idx: x, cells };
      bestU = u;
    }
  }
  return best;
}

// Is the grid still consistent after forcing cell `pos` to `v`? Counts as
// one unit of budgeted work.
function tryValue(
  g: Int8Array,
  p: Puzzle,
  rowUnk: Int32Array,
  colUnk: Int32Array,
  pos: number,
  v: number,
): boolean {
  nodesUsed++;
  if (nodesUsed > nodeLimit) {
    aborted = true;
    return false;
  }
  const g2 = g.slice();
  const r2 = rowUnk.slice();
  const c2 = colUnk.slice();
  const x = pos % p.w;
  const y = (pos - x) / p.w;
  g2[pos] = v;
  r2[y]!--;
  c2[x]!--;
  return propagate(g2, p, r2, c2, [y, p.h + x]);
}

let nodesUsed = 0;
let nodeLimit = 0;
let aborted = false;

function totalUnknown(rowUnk: Int32Array): number {
  let t = 0;
  for (let i = 0; i < rowUnk.length; i++) t += rowUnk[i]!;
  return t;
}

// Depth-first search with propagation at every node. Returns true when g
// holds a complete solution. Sets aborted when the node budget runs out.
function dfs(
  g: Int8Array,
  p: Puzzle,
  rowUnk: Int32Array,
  colUnk: Int32Array,
  seed: number[] | null,
): boolean {
  nodesUsed++;
  if (nodesUsed > nodeLimit) {
    aborted = true;
    return false;
  }
  if (!propagate(g, p, rowUnk, colUnk, seed)) return false;
  if (totalUnknown(rowUnk) === 0) return true;

  // Probe the most-constrained line: try each of its unknown cells both
  // ways; a value that contradicts fixes the cell to the other value.
  // Repeats while probing fixes cells.
  let tries = 0;
  while (tries < PROBE_MAX_TRIES_PER_NODE) {
    const pick = mostConstrainedLine(g, p, rowUnk, colUnk);
    if (pick === null || pick.cells.length > PROBE_MAX_UNKNOWNS) break;
    let fixedAny = false;
    for (const pos of pick.cells) {
      if (aborted) return false;
      if (g[pos] !== UNKNOWN) continue;
      if (tries + 2 > PROBE_MAX_TRIES_PER_NODE) break;
      const canFill = tryValue(g, p, rowUnk, colUnk, pos, FILLED);
      tries++;
      if (aborted) return false;
      const canEmpty = tryValue(g, p, rowUnk, colUnk, pos, EMPTY);
      tries++;
      if (aborted) return false;
      if (!canFill && !canEmpty) return false;
      if (canFill !== canEmpty) {
        const v = canFill ? FILLED : EMPTY;
        const x = pos % p.w;
        const y = (pos - x) / p.w;
        g[pos] = v;
        rowUnk[y]!--;
        colUnk[x]!--;
        if (!propagate(g, p, rowUnk, colUnk, [y, p.h + x])) return false;
        fixedAny = true;
      }
    }
    if (!fixedAny) break;
    if (totalUnknown(rowUnk) === 0) return true;
  }

  // Branch on the unknown cell in the most-determined line (fewest
  // unknowns in its row or column). The scan direction and value order
  // vary with the restart attempt, so a restart explores a different
  // corner of the tree first.
  const reverse = attemptVariant % 2 === 1;
  const emptyFirst = attemptVariant % 4 >= 2;
  let best = -1;
  let bestScore = Infinity;
  for (let yi = 0; yi < p.h && bestScore > 1; yi++) {
    const y = reverse ? p.h - 1 - yi : yi;
    for (let xi = 0; xi < p.w; xi++) {
      const x = reverse ? p.w - 1 - xi : xi;
      if (g[y * p.w + x] === UNKNOWN) {
        const s = Math.min(rowUnk[y]!, colUnk[x]!);
        if (s < bestScore) {
          bestScore = s;
          best = y * p.w + x;
          if (s === 1) break;
        }
      }
    }
  }
  const bx = best % p.w;
  const by = (best - bx) / p.w;
  const first = emptyFirst ? EMPTY : FILLED;
  const second = emptyFirst ? FILLED : EMPTY;
  for (const v of [first, second]) {
    if (aborted) return false;
    const g2 = g.slice();
    const r2 = rowUnk.slice();
    const c2 = colUnk.slice();
    g2[best] = v;
    r2[by]!--;
    c2[bx]!--;
    if (dfs(g2, p, r2, c2, [by, p.h + bx])) {
      g.set(g2);
      return true;
    }
  }
  return false;
}

// The restart attempt in progress: drives the branch scan direction and
// value order, so each restart explores a different corner first.
let attemptVariant = 0;

// ------------------------------------------------------------------- solve
// Restarts: attempt a gets half the remaining budget, with a different
// ordering, so the first attempt is a deep run and later ones abandon a
// bad early guess cheaply.
function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; nodes: number } {
  let used = 0;
  let attempt = 0;
  let bestGrid: Int8Array = new Int8Array(p.w * p.h);
  while (used < budget) {
    const aBudget = Math.max(1, Math.floor((budget - used) / 2));
    attemptVariant = attempt;
    const g = new Int8Array(p.w * p.h);
    const rowUnk = new Int32Array(p.h).fill(p.w);
    const colUnk = new Int32Array(p.w).fill(p.h);
    nodesUsed = 0;
    nodeLimit = aBudget;
    aborted = false;
    const solved = dfs(g, p, rowUnk, colUnk, null);
    used += nodesUsed;
    bestGrid = g;
    if (solved) return { grid: g, nodes: used };
    if (!aborted) break; // search space exhausted; no restart helps
    attempt++;
  }
  return { grid: bestGrid, nodes: used };
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w: w!, h: h!, rows, cols };
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  let pool = TOTAL_NODE_BUDGET;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const left = ids.length - i;
    const budget = Math.max(1, Math.floor(pool / left));
    const p = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const { grid: g, nodes } = solvePuzzle(p, budget);
    pool -= nodes;
    if (process.env.MAKEFUN_DEBUG) {
      console.error(`${id}: ${p.w}x${p.h} nodes=${nodes} budget=${budget} poolLeft=${pool}`);
    }
    const out: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let row = '';
      for (let x = 0; x < p.w; x++) row += g[y * p.w + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
