// Nonogram solver entry v5 (BP + exact DFS): exact per-line DP propagation + deterministic DFS.
// Branching: line with fewest unknowns; whole-line placements when that line
// has few placements, else a single cell. No wall clock, no randomness:
// budgets are counted in line-solve calls.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const GLOBAL = { units: 0 };
const GLOBAL_CAP = 550000;
const COUNT_CAP = 1000000;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function buildAutomaton(runs) {
  const k = runs.length;
  const prefix = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) prefix[j + 1] = prefix[j] + runs[j];
  const S = (k + 1) + prefix[k];
  const transF = new Int32Array(S).fill(-1);
  const transE = new Int32Array(S).fill(-1);
  for (let j = 0; j <= k; j++) {
    transE[j] = j;
    if (j < k) transF[j] = (k + 1) + prefix[j];
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= runs[j]; t++) {
      const s = (k + 1) + prefix[j] + (t - 1);
      if (t < runs[j]) transF[s] = s + 1;
      else transE[s] = j + 1;
    }
  }
  const accept = new Uint8Array(S);
  accept[k] = 1;
  if (k > 0) accept[(k + 1) + prefix[k - 1] + runs[k - 1] - 1] = 1;
  return { S, transF, transE, accept };
}

// Exact line solver. Returns null on contradiction, else { filled, empty }.
// With needCount, also returns { count, F, G } (count capped at COUNT_CAP).
function solveLine(cells, auto, needCount) {
  const n = cells.length;
  const { S, transF, transE, accept } = auto;
  if (!auto._F || auto._F.length < (n + 1) * S) {
    auto._F = new Uint8Array((n + 1) * S);
    auto._G = new Uint8Array((n + 1) * S);
    auto._cnt = new Float64Array(S);
    auto._nxt = new Float64Array(S);
  }
  const F = auto._F;
  F.fill(0, 0, (n + 1) * S);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    const base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!F[base + s]) continue;
      if (c !== EMPTY && transF[s] >= 0) F[next + transF[s]] = 1;
      if (c !== FILLED && transE[s] >= 0) F[next + transE[s]] = 1;
    }
  }
  let anyAccept = false;
  for (let s = 0; s < S; s++) if (accept[s] && F[n * S + s]) { anyAccept = true; break; }
  if (!anyAccept) return null;
  const G = auto._G;
  G.fill(0, 0, (n + 1) * S);
  for (let s = 0; s < S; s++) if (accept[s]) G[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i];
    const base = i * S, next = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!F[base + s]) continue;
      let ok = false;
      if (c !== EMPTY && transF[s] >= 0 && G[next + transF[s]]) ok = true;
      else if (c !== FILLED && transE[s] >= 0 && G[next + transE[s]]) ok = true;
      if (ok) G[base + s] = 1;
    }
  }
  const filled = new Array(n).fill(false);
  const empty = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    if (c === FILLED) { filled[i] = true; continue; }
    if (c === EMPTY) { empty[i] = true; continue; }
    const base = i * S, next = (i + 1) * S;
    let canF = false, canE = false;
    for (let s = 0; s < S && !(canF && canE); s++) {
      if (!F[base + s] || !G[base + s]) continue;
      if (transF[s] >= 0 && G[next + transF[s]]) canF = true;
      if (transE[s] >= 0 && G[next + transE[s]]) canE = true;
    }
    if (!canF && !canE) return null;
    filled[i] = canF && !canE;
    empty[i] = canE && !canF;
  }
  if (!needCount) return { filled, empty };
  let cnt = auto._cnt;
  let nxt = auto._nxt;
  cnt.fill(0);
  cnt[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    nxt.fill(0);
    for (let s = 0; s < S; s++) {
      if (cnt[s] === 0) continue;
      if (c !== EMPTY && transF[s] >= 0) nxt[transF[s]] = Math.min(COUNT_CAP, nxt[transF[s]] + cnt[s]);
      if (c !== FILLED && transE[s] >= 0) nxt[transE[s]] = Math.min(COUNT_CAP, nxt[transE[s]] + cnt[s]);
    }
    const tmp = cnt; cnt = nxt; nxt = tmp;
  }
  let count = 0;
  for (let s = 0; s < S; s++) if (accept[s]) count = Math.min(COUNT_CAP, count + cnt[s]);
  return { filled, empty, count, F, G };
}

function enumeratePlacements(cells, auto, F, G, cap) {
  const n = cells.length;
  const { S, transF, transE, accept } = auto;
  const out = [];
  const cur = new Int8Array(n);
  function rec(i, s) {
    if (out.length >= cap) return;
    if (i === n) { if (accept[s]) out.push(Int8Array.from(cur)); return; }
    const c = cells[i];
    const next = (i + 1) * S;
    if (c !== EMPTY && transF[s] >= 0 && G[next + transF[s]]) { cur[i] = FILLED; rec(i + 1, transF[s]); }
    if (out.length >= cap) return;
    if (c !== FILLED && transE[s] >= 0 && G[next + transE[s]]) { cur[i] = EMPTY; rec(i + 1, transE[s]); }
  }
  rec(0, 0);
  return out;
}


// ---- Belief propagation phase (sum-product over row/col factors) ----
const BP_EPS = 1e-9;
function lineMarginals(w, auto) {
  const n = w.length;
  const { S, transF, transE, accept } = auto;
  if (!auto._alpha || auto._alpha.length < (n + 1) * S) {
    auto._alpha = new Float64Array((n + 1) * S);
    auto._beta = new Float64Array((n + 1) * S);
    auto._marg = new Float64Array(n);
  }
  const alpha = auto._alpha, beta = auto._beta, marg = auto._marg;
  alpha.fill(0, 0, (n + 1) * S);
  alpha[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    const wf = w[i], we = 1 - w[i];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s];
      if (a === 0) continue;
      if (transF[s] >= 0 && wf > 0) alpha[next + transF[s]] += a * wf;
      if (transE[s] >= 0 && we > 0) alpha[next + transE[s]] += a * we;
    }
    for (let s = 0; s < S; s++) sum += alpha[next + s];
    if (sum === 0) return null;
    for (let s = 0; s < S; s++) alpha[next + s] /= sum;
  }
  let acc = 0;
  for (let s = 0; s < S; s++) if (accept[s]) acc += alpha[n * S + s];
  if (acc === 0) return null;
  beta.fill(0, 0, (n + 1) * S);
  for (let s = 0; s < S; s++) beta[n * S + s] = accept[s] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, next = (i + 1) * S;
    const wf = w[i], we = 1 - w[i];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (transF[s] >= 0 && wf > 0) v += wf * beta[next + transF[s]];
      if (transE[s] >= 0 && we > 0) v += we * beta[next + transE[s]];
      beta[base + s] = v;
      sum += v;
    }
    if (sum === 0) return null;
    for (let s = 0; s < S; s++) beta[base + s] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const base = i * S, next = (i + 1) * S;
    const wf = w[i], we = 1 - w[i];
    let pf = 0, pe = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s];
      if (a === 0) continue;
      if (transF[s] >= 0 && wf > 0) pf += a * wf * beta[next + transF[s]];
      if (transE[s] >= 0 && we > 0) pe += a * we * beta[next + transE[s]];
    }
    const tot = pf + pe;
    if (tot === 0) return null;
    marg[i] = pf / tot;
  }
  return marg;
}

// Returns { fixed: Int8Array(-1/0/1), fixedCount, beliefs: Float64Array, solved }
function solveBPPhase(puzzle, bpBudget, conservative) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowAuto = rows.map(buildAutomaton);
  const colAuto = cols.map(buildAutomaton);
  const fixed = new Int8Array(W * H).fill(-1);
  const rowMsg = new Float64Array(W * H).fill(0.5);
  const colMsg = new Float64Array(W * H).fill(0.5);
  const wLine = new Float64Array(Math.max(W, H));
  const beliefs = new Float64Array(W * H).fill(0.5);
  let calls = 0;
  const damping = 0.3, bpIters = 12;
  function cavity(idx, fromRow) {
    if (fixed[idx] >= 0) return fixed[idx];
    return fromRow ? colMsg[idx] : rowMsg[idx];
  }
  function runBP() {
    for (let it = 0; it < bpIters; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) wLine[x] = cavity(y * W + x, true);
        calls++; GLOBAL.units++;
        const marg = lineMarginals(wLine.subarray(0, W), rowAuto[y]);
        if (!marg) return false;
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (fixed[idx] >= 0) continue;
          const w = Math.min(1 - BP_EPS, Math.max(BP_EPS, wLine[x]));
          const m = Math.min(1 - BP_EPS, Math.max(BP_EPS, marg[x]));
          const qf = m / w, qe = (1 - m) / (1 - w);
          rowMsg[idx] = (1 - damping) * (qf / (qf + qe)) + damping * rowMsg[idx];
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) wLine[y] = cavity(y * W + x, false);
        calls++; GLOBAL.units++;
        const marg = lineMarginals(wLine.subarray(0, H), colAuto[x]);
        if (!marg) return false;
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          if (fixed[idx] >= 0) continue;
          const w = Math.min(1 - BP_EPS, Math.max(BP_EPS, wLine[y]));
          const m = Math.min(1 - BP_EPS, Math.max(BP_EPS, marg[y]));
          const qf = m / w, qe = (1 - m) / (1 - w);
          colMsg[idx] = (1 - damping) * (qf / (qf + qe)) + damping * colMsg[idx];
        }
      }
      if (calls >= bpBudget) return true;
    }
    return true;
  }
  function belief(idx) {
    if (fixed[idx] >= 0) return fixed[idx];
    const rm = rowMsg[idx], cm = colMsg[idx];
    const pf = rm * cm, pe = (1 - rm) * (1 - cm);
    return pf / (pf + pe);
  }
  let fixedCount = 0;
  let snapshot = null, snapshotCount = 0;
  while (fixedCount < W * H && calls < bpBudget) {
    if (!runBP()) {
      if (snapshot) { fixed.set(snapshot); fixedCount = snapshotCount; }
      break;
    }
    snapshot = Int8Array.from(fixed); snapshotCount = fixedCount;
    const cand = [];
    for (let idx = 0; idx < W * H; idx++) {
      if (fixed[idx] >= 0) continue;
      const b = belief(idx);
      beliefs[idx] = b;
      cand.push([Math.abs(b - 0.5), idx, b >= 0.5 ? 1 : 0, b]);
    }
    cand.sort((a, b2) => b2[0] - a[0]);
    const remaining = W * H - fixedCount;
    const K = conservative ? 1 : Math.max(10, Math.floor(remaining * 0.02));
    const hi = conservative ? 0.999 : 0.995;
    let newly = 0;
    for (let i = 0; i < cand.length; i++) {
      const [, idx, val, b] = cand[i];
      if (b > hi || b < 1 - hi || i < K) { fixed[idx] = val; newly++; }
      else break;
    }
    if (newly === 0) break;
    fixedCount += newly;
  }
  for (let idx = 0; idx < W * H; idx++) beliefs[idx] = belief(idx);
  return { fixed, fixedCount, beliefs, solved: fixedCount === W * H };
}

function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => { const out = []; let run = 0; for (const c of cells) { if (c === FILLED) run++; else if (run) { out.push(run); run = 0; } } if (run) out.push(run); return out; };
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) cells.push(grid[y * W + x]);
    const got = clueOf(cells);
    if (got.length !== rows[y].length || got.some((v, i) => v !== rows[y][i])) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) cells.push(grid[y * W + x]);
    const got = clueOf(cells);
    if (got.length !== cols[x].length || got.some((v, i) => v !== cols[x][i])) return false;
  }
  return true;
}

let rngState = 1;
function rngNext() { rngState = (rngState * 1664525 + 1013904223) >>> 0; return rngState / 4294967296; }
function solvePuzzle(puzzle, workBudget, attempts, initGrid, beliefs) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowAuto = rows.map(buildAutomaton);
  const colAuto = cols.map(buildAutomaton);
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  let work = 0;
  let capWork = Infinity;
  let curAttempt = 0;
  let best = null;
  let bestKnown = -1;

  function propagate(g, dirtyRows, dirtyCols) {
    const rowQueue = [], colQueue = [];
    const inRowQ = new Uint8Array(H), inColQ = new Uint8Array(W);
    for (let y = 0; y < H; y++) if (dirtyRows[y]) { rowQueue.push(y); inRowQ[y] = 1; }
    for (let x = 0; x < W; x++) if (dirtyCols[x]) { colQueue.push(x); inColQ[x] = 1; }
    let ri = 0, ci = 0;
    while (ri < rowQueue.length || ci < colQueue.length) {
      while (ri < rowQueue.length) {
        const y = rowQueue[ri++]; inRowQ[y] = 0;
        for (let x = 0; x < W; x++) rowCells[x] = g[y * W + x];
        work++; GLOBAL.units++;
        const res = solveLine(rowCells, rowAuto[y], false);
        if (!res) return false;
        for (let x = 0; x < W; x++) {
          const idx = y * W + x;
          if (g[idx] !== UNKNOWN) continue;
          if (res.filled[x]) { g[idx] = FILLED; if (!inColQ[x]) { colQueue.push(x); inColQ[x] = 1; } }
          else if (res.empty[x]) { g[idx] = EMPTY; if (!inColQ[x]) { colQueue.push(x); inColQ[x] = 1; } }
        }
      }
      while (ci < colQueue.length) {
        const x = colQueue[ci++]; inColQ[x] = 0;
        for (let y = 0; y < H; y++) colCells[y] = g[y * W + x];
        work++; GLOBAL.units++;
        const res = solveLine(colCells, colAuto[x], false);
        if (!res) return false;
        for (let y = 0; y < H; y++) {
          const idx = y * W + x;
          if (g[idx] !== UNKNOWN) continue;
          if (res.filled[y]) { g[idx] = FILLED; if (!inRowQ[y]) { rowQueue.push(y); inRowQ[y] = 1; } }
          else if (res.empty[y]) { g[idx] = EMPTY; if (!inRowQ[y]) { rowQueue.push(y); inRowQ[y] = 1; } }
        }
      }
    }
    return true;
  }

  function countKnown(g) {
    let c = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) c++;
    return c;
  }

  function verify(g) {
    const lineOk = (cells, runs) => {
      const got = [];
      let cur = 0;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === FILLED) cur++;
        else if (cur > 0) { got.push(cur); cur = 0; }
      }
      if (cur > 0) got.push(cur);
      if (got.length !== runs.length) return false;
      for (let i = 0; i < got.length; i++) if (got[i] !== runs[i]) return false;
      return true;
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowCells[x] = g[y * W + x];
      if (!lineOk(rowCells, rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colCells[y] = g[y * W + x];
      if (!lineOk(colCells, cols[x])) return false;
    }
    return true;
  }

  function dfs(g) {
    if (work >= capWork) return null;
    const known = countKnown(g);
    if (known > bestKnown) { bestKnown = known; best = Int8Array.from(g); }
    if (known === W * H) return verify(g) ? g : null;
    // Line with fewest unknowns.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) { rowUnknown[y]++; colUnknown[x]++; }
    let bestIsRow = true, bestIdx = -1, bestUnk = Infinity;
    for (let y = 0; y < H; y++) if (rowUnknown[y] > 0 && rowUnknown[y] < bestUnk) { bestUnk = rowUnknown[y]; bestIsRow = true; bestIdx = y; }
    for (let x = 0; x < W; x++) if (colUnknown[x] > 0 && colUnknown[x] < bestUnk) { bestUnk = colUnknown[x]; bestIsRow = false; bestIdx = x; }
    if (bestIdx < 0) return null;
    let cells, auto, runs;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) rowCells[x] = g[bestIdx * W + x];
      cells = Int8Array.from(rowCells); auto = rowAuto[bestIdx]; runs = rows[bestIdx];
    } else {
      for (let y = 0; y < H; y++) colCells[y] = g[y * W + bestIdx];
      cells = Int8Array.from(colCells); auto = colAuto[bestIdx]; runs = cols[bestIdx];
    }
    work++; GLOBAL.units++;
    const res = solveLine(cells, auto, true);
    if (!res) return null;
    if (res.count <= 24) {
      const placements = enumeratePlacements(cells, auto, res.F, res.G, 24);
      for (const p of placements) {
        const g2 = Int8Array.from(g);
        const dR = new Uint8Array(H), dC = new Uint8Array(W);
        if (bestIsRow) {
          for (let x = 0; x < W; x++) { g2[bestIdx * W + x] = p[x]; dC[x] = 1; }
        } else {
          for (let y = 0; y < H; y++) { g2[y * W + bestIdx] = p[y]; dR[y] = 1; }
        }
        if (propagate(g2, dR, dC)) {
          const solved = dfs(g2);
          if (solved) return solved;
        }
        if (work >= capWork) return null;
      }
      return null;
    }
    // Single-cell branch: unknown cell in this line with fewest cross unknowns.
    let pos = -1, bestCross = Infinity;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const cross = bestIsRow ? colUnknown[i] : rowUnknown[i];
      if (cross < bestCross) { bestCross = cross; pos = i; }
    }
    if (pos < 0) return null;
    const gy = bestIsRow ? bestIdx : pos;
    const gx = bestIsRow ? pos : bestIdx;
    let runSum = 0;
    for (const r of runs) runSum += r;
    const order = beliefs && curAttempt === 0
      ? (beliefs[gy * W + gx] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED])
      : (rngNext() < 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED]);
    for (const v of order) {
      const g2 = Int8Array.from(g);
      g2[gy * W + gx] = v;
      const dR = new Uint8Array(H); dR[gy] = 1;
      const dC = new Uint8Array(W); dC[gx] = 1;
      if (propagate(g2, dR, dC)) {
        const solved = dfs(g2);
        if (solved) return solved;
      }
      if (work >= capWork) return null;
    }
    return null;
  }

  const allR = new Uint8Array(H).fill(1);
  const allC = new Uint8Array(W).fill(1);
  const perAttempt = Math.max(2000, Math.floor(workBudget / attempts));
  let lastGrid = new Int8Array(W * H);
  for (let a = 0; a < attempts; a++) {
    curAttempt = a;
    rngState = (987654321 + a * 2654435761 + W * 131 + H * 17) >>> 0;
    work = 0;
    capWork = perAttempt;
    const grid = initGrid && a === 0 ? Int8Array.from(initGrid) : new Int8Array(W * H);
    if (!propagate(grid, allR, allC)) { if (a === 0 && initGrid) continue; capWork = Infinity; return { grid, solved: false }; }
    lastGrid = grid;
    const solved = dfs(grid);
    if (solved) { capWork = Infinity; return { grid: solved, solved: true }; }
  }
  capWork = Infinity;
  return { grid: best ?? lastGrid, solved: false };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const area = puzzle.width * puzzle.height;
  const rem = () => Math.max(0, GLOBAL_CAP - GLOBAL.units);
  const bpBudget = Math.min(area <= 900 ? 15000 : area <= 2600 ? 40000 : 50000, Math.floor(rem() * 0.35));
  const bp = solveBPPhase(puzzle, bpBudget, false);
  let grid = null;
  if (bp.solved) {
    const g = new Int8Array(area);
    for (let i = 0; i < area; i++) g[i] = bp.fixed[i] === 1 ? FILLED : EMPTY;
    if (verifyGrid(puzzle, g)) grid = g;
  }
  if (!grid) {
    const bp2 = solveBPPhase(puzzle, Math.min(area <= 2600 ? 60000 : 90000, Math.floor(rem() * 0.5)), true);
    if (bp2.solved) {
      const g = new Int8Array(area);
      for (let i = 0; i < area; i++) g[i] = bp2.fixed[i] === 1 ? FILLED : EMPTY;
      if (verifyGrid(puzzle, g)) grid = g;
    }
    if (!grid && bp2.fixedCount > bp.fixedCount) {
      const init = new Int8Array(area);
      for (let i = 0; i < area; i++) init[i] = bp2.fixed[i] === 1 ? FILLED : bp2.fixed[i] === 0 ? EMPTY : UNKNOWN;
      const r = solvePuzzle(puzzle, Math.min(40000, rem()), 2, init, bp2.beliefs);
      if (r.solved) grid = r.grid;
    }
  }
  if (!grid && bp.fixedCount > 0) {
    const init = new Int8Array(area);
    for (let i = 0; i < area; i++) init[i] = bp.fixed[i] === 1 ? FILLED : bp.fixed[i] === 0 ? EMPTY : UNKNOWN;
    const r = solvePuzzle(puzzle, Math.min(40000, rem()), 2, init, bp.beliefs);
    if (r.solved) grid = r.grid;
  }
  if (!grid) {
    const budget = Math.min(area <= 900 ? 15000 : area <= 2600 ? 80000 : 40000, rem());
    const attempts = area <= 900 ? 1 : 4;
    grid = solvePuzzle(puzzle, budget, attempts, null, bp.beliefs).grid;
  }
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
