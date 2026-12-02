// Nonogram solver.
// Small / high-density puzzles: exact line solving (automaton DP) with
// queue propagation, then DFS branching on the most uncertain cell.
// Large / density-~0.5 puzzles, where line solving alone forces almost
// nothing: belief propagation between row and column factors (weighted
// line marginals), then decimation of the most confident cells in batches
// with backtracking, restarting with different BP parameters on failure.
// A global work budget is shared across the set: every large puzzle gets
// a first attempt before any gets a retry. All search is budgeted by work
// (line solves), never by clock, and every tie-break is fixed, so output
// is deterministic.
const fs = require('node:fs');
const path = require('node:path');

// ---- line automaton -------------------------------------------------------
// States, in order, for blocks L[0..k-1]:
//   A_b        between blocks, block b not started (separator satisfied)
//   (b,t)      inside block b, t cells filled so far, 1 <= t < L_b
//   C_b        block b just completed, next cell must be empty (or end)
//   A_k        all blocks done
// Every transition goes to the same state or the next one, so the set of
// reachable states at each position is a contiguous range.
function buildLine(cells, clue) {
  const k = clue.length;
  const emptyNext = [];
  const fillNext = [];
  const accept = [];
  const aId = [];
  const cId = [];
  for (let b = 0; b < k; b++) {
    aId.push(emptyNext.length);
    emptyNext.push(-2); fillNext.push(-2); accept.push(0);
    for (let t = 1; t < clue[b]; t++) { emptyNext.push(-1); fillNext.push(-2); accept.push(0); }
    cId.push(emptyNext.length);
    emptyNext.push(-2); fillNext.push(-1); accept.push(b === k - 1 ? 1 : 0);
  }
  const doneId = emptyNext.length;
  emptyNext.push(doneId); fillNext.push(-1); accept.push(1);
  for (let b = 0; b < k; b++) {
    emptyNext[aId[b]] = aId[b];
    fillNext[aId[b]] = clue[b] === 1 ? cId[b] : aId[b] + 1;
    for (let t = 1; t < clue[b]; t++) {
      const id = aId[b] + t;
      fillNext[id] = t + 1 === clue[b] ? cId[b] : id + 1;
    }
    emptyNext[cId[b]] = b + 1 < k ? aId[b + 1] : doneId;
  }
  // Delta encoding: empty transition goes to s+emptyDelta[s] (0 or 1, -1 =
  // forbidden); filled transition always goes to s+1 when fillW[s] is 1.
  const S = emptyNext.length;
  const emptyDelta = new Int8Array(S);
  const emptySelfW = new Float64Array(S);
  const emptyNextW = new Float64Array(S);
  const fillW = new Float64Array(S);
  for (let s = 0; s < S; s++) {
    emptyDelta[s] = emptyNext[s] < 0 ? -1 : emptyNext[s] - s;
    if (emptyNext[s] === s) emptySelfW[s] = 1;
    if (emptyNext[s] === s + 1) emptyNextW[s] = 1;
    if (fillNext[s] >= 0) fillW[s] = 1;
  }
  return {
    cells, clue, n: cells.length,
    emptyDelta, emptySelfW, emptyNextW, fillW,
    accept: Uint8Array.from(accept),
    states: S,
  };
}

// Scratch buffers, sized once per puzzle, reused by every line solve.
let scrF = null, scrB = null, scrFF = null, scrBF = null;
let scrLoF = null, scrHiF = null, scrLoB = null, scrHiB = null;
function sizeScratch(maxN, maxS) {
  const need = (maxN + 1) * maxS;
  if (!scrF || scrF.length < need) {
    scrF = new Uint8Array(need);
    scrB = new Uint8Array(need);
    scrFF = new Float64Array(need);
    scrBF = new Float64Array(need);
  }
  if (!scrLoF || scrLoF.length < maxN + 1) {
    scrLoF = new Int16Array(maxN + 1);
    scrHiF = new Int16Array(maxN + 1);
    scrLoB = new Int16Array(maxN + 1);
    scrHiB = new Int16Array(maxN + 1);
  }
}

// Boolean forward/backward DP over reachable state ranges. Returns false on
// contradiction; otherwise fills `forced` (length n: -1 unknown, 0 empty,
// 1 filled) with cells taking the same value in every consistent placement.
function lineForced(grid, line, forced) {
  const { cells, n, emptyDelta, fillW, accept, states: S } = line;
  const F = scrF, B = scrB, loF = scrLoF, hiF = scrHiF, loB = scrLoB, hiB = scrHiB;
  let lo = 0, hi = 0;
  F[0] = 1; loF[0] = 0; hiF[0] = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]];
    const base = i * S, next = (i + 1) * S;
    const top = Math.min(hi + 1, S - 1);
    F.fill(0, next + lo, next + top + 1);
    for (let s = lo; s <= hi; s++) {
      if (!F[base + s]) continue;
      if (v !== 1) { const d = emptyDelta[s]; if (d >= 0) F[next + s + d] = 1; }
      if (v !== 0 && fillW[s]) F[next + s + 1] = 1;
    }
    let nlo = lo, nhi = top;
    while (nlo <= nhi && !F[next + nlo]) nlo++;
    while (nhi >= nlo && !F[next + nhi]) nhi--;
    if (nhi < nlo) return false;
    lo = nlo; hi = nhi; loF[i + 1] = lo; hiF[i + 1] = hi;
  }
  B.fill(0, n * S + lo, n * S + hi + 1);
  let blo = S, bhi = -1;
  for (let s = lo; s <= hi; s++) {
    if (accept[s] && F[n * S + s]) { B[n * S + s] = 1; if (s < blo) blo = s; if (s > bhi) bhi = s; }
  }
  if (bhi < 0) return false;
  loB[n] = blo; hiB[n] = bhi;
  for (let i = n - 1; i >= 0; i--) {
    const v = grid[cells[i]];
    const base = i * S, next = (i + 1) * S;
    const plo = Math.max(0, blo - 1), phi = bhi;
    B.fill(0, base + plo, base + phi + 1);
    for (let s = plo; s <= phi; s++) {
      let ok = 0;
      if (v !== 1) { const d = emptyDelta[s]; if (d >= 0) { const t = s + d; if (t >= blo && t <= bhi && B[next + t]) ok = 1; } }
      if (!ok && v !== 0 && fillW[s]) { const t = s + 1; if (t >= blo && t <= bhi && B[next + t]) ok = 1; }
      if (ok) B[base + s] = 1;
    }
    let nlo = plo, nhi = phi;
    while (nlo <= nhi && !B[base + nlo]) nlo++;
    while (nhi >= nlo && !B[base + nhi]) nhi--;
    if (nhi < nlo) return false;
    blo = nlo; bhi = nhi; loB[i] = blo; hiB[i] = bhi;
  }
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]];
    if (v >= 0) { forced[i] = v; continue; }
    const base = i * S, next = (i + 1) * S;
    const blo2 = loB[i + 1], bhi2 = hiB[i + 1];
    let canE = 0, canF = 0;
    for (let s = loF[i]; s <= hiF[i] && !(canE && canF); s++) {
      if (!F[base + s]) continue;
      if (!canE) { const d = emptyDelta[s]; if (d >= 0) { const t = s + d; if (t >= blo2 && t <= bhi2 && B[next + t]) canE = 1; } }
      if (!canF && fillW[s]) { const t = s + 1; if (t >= blo2 && t <= bhi2 && B[next + t]) canF = 1; }
    }
    if (!canE && !canF) return false;
    forced[i] = canE && canF ? -1 : canF ? 1 : 0;
  }
  return true;
}

// Marginal probability each cell is filled over all consistent placements,
// weighted per cell by rW[i] = odds the cell is filled (null = uniform).
// Forward/backward counts are rescaled per layer; the scale is common to
// both transitions at a cell, so the ratio is exact.
function lineMarginals(grid, line, out, rW) {
  const { cells, n, emptySelfW, emptyNextW, fillW, accept, states: S } = line;
  const F = scrFF, B = scrBF, loF = scrLoF, hiF = scrHiF, loB = scrLoB, hiB = scrHiB;
  let lo = 0, hi = 0;
  F[0] = 1; loF[0] = 0; hiF[0] = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]];
    const rw = rW ? rW[i] : 1;
    const base = i * S, next = (i + 1) * S;
    const top = Math.min(hi + 1, S - 1);
    F.fill(0, next + lo, next + top + 1);
    let sum = 0;
    if (v < 0) {
      for (let s = lo; s <= hi; s++) {
        const f = F[base + s];
        if (f === 0) continue;
        const a = f * emptySelfW[s];
        const b = f * (emptyNextW[s] + fillW[s] * rw);
        F[next + s] += a;
        if (s < S - 1) F[next + s + 1] += b;
        sum += a + b;
      }
    } else if (v === 0) {
      for (let s = lo; s <= hi; s++) {
        const f = F[base + s];
        if (f === 0) continue;
        const a = f * emptySelfW[s];
        const b = f * emptyNextW[s];
        F[next + s] += a;
        if (s < S - 1) F[next + s + 1] += b;
        sum += a + b;
      }
    } else {
      for (let s = lo; s <= hi; s++) {
        const f = F[base + s];
        if (f === 0) continue;
        const b = f * fillW[s] * rw;
        if (s < S - 1) F[next + s + 1] += b;
        sum += b;
      }
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    let nlo = lo, nhi = top;
    for (let s = lo; s <= top; s++) F[next + s] *= inv;
    while (nlo <= nhi && F[next + nlo] === 0) nlo++;
    while (nhi >= nlo && F[next + nhi] === 0) nhi--;
    if (nhi < nlo) return false;
    lo = nlo; hi = nhi; loF[i + 1] = lo; hiF[i + 1] = hi;
  }
  B.fill(0, n * S + lo, n * S + hi + 1);
  let blo = S, bhi = -1;
  for (let s = lo; s <= hi; s++) {
    if (accept[s] && F[n * S + s] > 0) { B[n * S + s] = 1; if (s < blo) blo = s; if (s > bhi) bhi = s; }
  }
  if (bhi < 0) return false;
  loB[n] = blo; hiB[n] = bhi;
  if (blo > 0) B[n * S + blo - 1] = 0;
  if (bhi < S - 1) B[n * S + bhi + 1] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const v = grid[cells[i]];
    const rw = rW ? rW[i] : 1;
    const base = i * S, next = (i + 1) * S;
    const plo = Math.max(0, blo - 1), phi = bhi;
    let tot = 0;
    if (v < 0) {
      for (let s = plo; s <= phi; s++) {
        const val = emptySelfW[s] * B[next + s]
          + (emptyNextW[s] + fillW[s] * rw) * (s < S - 1 ? B[next + s + 1] : 0);
        B[base + s] = val;
        tot += val;
      }
    } else if (v === 0) {
      for (let s = plo; s <= phi; s++) {
        const val = emptySelfW[s] * B[next + s]
          + emptyNextW[s] * (s < S - 1 ? B[next + s + 1] : 0);
        B[base + s] = val;
        tot += val;
      }
    } else {
      for (let s = plo; s <= phi; s++) {
        const val = fillW[s] * rw * (s < S - 1 ? B[next + s + 1] : 0);
        B[base + s] = val;
        tot += val;
      }
    }
    if (tot === 0) return false;
    const inv = 1 / tot;
    let nlo = plo, nhi = phi;
    for (let s = plo; s <= phi; s++) B[base + s] *= inv;
    while (nlo <= nhi && B[base + nlo] === 0) nlo++;
    while (nhi >= nlo && B[base + nhi] === 0) nhi--;
    if (nhi < nlo) return false;
    blo = nlo; bhi = nhi; loB[i] = blo; hiB[i] = bhi;
    if (blo > 0) B[base + blo - 1] = 0;
    if (bhi < S - 1) B[base + bhi + 1] = 0;
  }
  for (let i = 0; i < n; i++) {
    const v = grid[cells[i]];
    if (v >= 0) { out[i] = v; continue; }
    const rw = rW ? rW[i] : 1;
    const base = i * S, next = (i + 1) * S;
    const slo = Math.max(loF[i], loB[i + 1] - 1);
    const shi = Math.min(hiF[i], hiB[i + 1]);
    let e = 0, f = 0;
    for (let s = slo; s <= shi; s++) {
      const fv = F[base + s];
      if (fv === 0) continue;
      const bNext = s < S - 1 ? B[next + s + 1] : 0;
      e += fv * (emptySelfW[s] * B[next + s] + emptyNextW[s] * bNext);
      f += fv * fillW[s] * rw * bNext;
    }
    out[i] = e + f > 0 ? f / (e + f) : 0.5;
  }
  return true;
}

// ---- puzzle ---------------------------------------------------------------
class Puzzle {
  constructor(w, h, rowClues, colClues) {
    this.w = w; this.h = h;
    this.lines = [];
    let maxS = 0;
    for (let r = 0; r < h; r++) {
      const cells = new Int32Array(w);
      for (let c = 0; c < w; c++) cells[c] = r * w + c;
      const line = buildLine(cells, rowClues[r]);
      this.lines.push(line);
      if (line.states > maxS) maxS = line.states;
    }
    for (let c = 0; c < w; c++) {
      const cells = new Int32Array(h);
      for (let r = 0; r < h; r++) cells[r] = r * w + c;
      const line = buildLine(cells, colClues[c]);
      this.lines.push(line);
      if (line.states > maxS) maxS = line.states;
    }
    sizeScratch(Math.max(w, h), maxS);
    this.forced = new Int8Array(Math.max(w, h));
    this.marg = new Float64Array(Math.max(w, h));
    this.rW = new Float64Array(Math.max(w, h));
    this.work = 0; // line solves spent
    let filled = 0;
    for (const clue of rowClues) for (const L of clue) filled += L;
    const p0 = filled / (w * h);
    this.priorLO = Math.log(p0 / (1 - p0));
    this.seed = (filled * 2654435761 + w * 40503 + h * 65599) >>> 0;
  }

  // Propagate forced cells from the given seed lines. Mutates grid.
  propagate(grid, seeds) {
    const { w, h, lines, forced } = this;
    const inQ = new Uint8Array(lines.length);
    const queue = [];
    for (const s of seeds) if (!inQ[s]) { inQ[s] = 1; queue.push(s); }
    for (let head = 0; head < queue.length; head++) {
      const li = queue[head];
      inQ[li] = 0;
      const line = lines[li];
      this.work++;
      if (!lineForced(grid, line, forced)) return false;
      const isRow = li < h;
      for (let i = 0; i < line.n; i++) {
        const f = forced[i];
        if (f < 0) continue;
        const cell = line.cells[i];
        if (grid[cell] >= 0) continue;
        grid[cell] = f;
        const perp = isRow ? h + (cell % w) : (cell / w) | 0;
        if (!inQ[perp]) { inQ[perp] = 1; queue.push(perp); }
      }
    }
    return true;
  }

  allLines() {
    const a = [];
    for (let i = 0; i < this.lines.length; i++) a.push(i);
    return a;
  }

  // Combined per-cell filled probability from row and column marginals.
  cellProbs(grid) {
    const { w, h, lines, marg } = this;
    const rowP = new Float64Array(w * h).fill(0.5);
    const colP = new Float64Array(w * h).fill(0.5);
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      let hasUnknown = false;
      for (let i = 0; i < line.n; i++) if (grid[line.cells[i]] < 0) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      this.work++;
      if (!lineMarginals(grid, line, marg, null)) continue;
      const dst = li < h ? rowP : colP;
      for (let i = 0; i < line.n; i++) dst[line.cells[i]] = marg[i];
    }
    const p = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) {
      if (grid[i] >= 0) { p[i] = grid[i]; continue; }
      const a = Math.min(0.999999, Math.max(0.000001, rowP[i]));
      const b = Math.min(0.999999, Math.max(0.000001, colP[i]));
      const odds = (a / (1 - a)) * (b / (1 - b));
      p[i] = odds / (1 + odds);
    }
    return p;
  }
}

// ---- belief propagation ---------------------------------------------------
// msgR/msgC hold log-odds messages from each line factor to its cells; a
// cell's belief log-odds is priorLO + msgR + msgC. One sweep updates every
// row line using column messages as per-cell weights, then every column
// line using the fresh row messages. Stops early when messages settle.
// Optional reinforcement (reinf > 0) nudges messages toward the current
// belief each sweep, polarizing BP out of some bad fixed points.
function bpSweeps(puz, grid, msgR, msgC, sweeps, damp, reinf) {
  const { w, h, lines, marg, rW, priorLO } = puz;
  let meanChange = 0;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let change = 0, count = 0;
    for (let phase = 0; phase < 2; phase++) {
      const from = phase === 0 ? 0 : h;
      const to = phase === 0 ? h : h + w;
      const msgSelf = phase === 0 ? msgR : msgC;
      const msgPerp = phase === 0 ? msgC : msgR;
      for (let li = from; li < to; li++) {
        const line = lines[li];
        let hasUnknown = false;
        for (let i = 0; i < line.n; i++) {
          const cell = line.cells[i];
          if (grid[cell] < 0) {
            hasUnknown = true;
            const lo = Math.max(-12, Math.min(12, priorLO + msgPerp[cell]));
            rW[i] = Math.exp(lo);
          } else rW[i] = 1;
        }
        if (!hasUnknown) continue;
        puz.work++;
        if (!lineMarginals(grid, line, marg, rW)) return -1;
        for (let i = 0; i < line.n; i++) {
          const cell = line.cells[i];
          if (grid[cell] >= 0) continue;
          const p = Math.min(1 - 1e-9, Math.max(1e-9, marg[i]));
          let lo = Math.log(p / (1 - p)) - priorLO - msgPerp[cell];
          lo = Math.max(-15, Math.min(15, lo));
          const old = msgSelf[cell];
          const next = damp * old + (1 - damp) * lo;
          msgSelf[cell] = next;
          change += Math.abs(next - old);
          count++;
        }
      }
    }
    if (reinf) {
      for (let i = 0; i < w * h; i++) {
        if (grid[i] >= 0) continue;
        const d = reinf * Math.tanh((priorLO + msgR[i] + msgC[i]) / 2);
        msgR[i] += d / 2; msgC[i] += d / 2;
      }
    }
    meanChange = count ? change / count : 0;
    if (!reinf && meanChange < 0.002) break;
  }
  return meanChange;
}

function beliefLO(puz, msgR, msgC, cell) {
  return puz.priorLO + msgR[cell] + msgC[cell];
}

function verifyGrid(puz, grid) {
  const g = Int8Array.from(grid);
  return puz.propagate(g, puz.allLines());
}

// BP + decimation: run BP, fix the most confident batch of unknown cells
// to their belief values, propagate, repeat with warm-started messages.
// If a batch leads to contradiction (now or deeper), backtrack: fix only
// the batch's least confident cell to the opposite value.
function bpDecimate(puz, baseGrid, budget, opts) {
  const area = puz.w * puz.h;
  const startWork = puz.work;
  // Deterministic pseudo-random initial messages for restart diversity.
  let rngState = (puz.seed ^ (opts.salt * 2246822519)) >>> 0;
  const rand = () => {
    rngState = (rngState * 1664525 + 1013904223) >>> 0;
    return rngState / 4294967296;
  };
  const msgR0 = new Float64Array(area);
  const msgC0 = new Float64Array(area);
  if (opts.noise > 0) {
    for (let i = 0; i < area; i++) {
      msgR0[i] = (rand() * 2 - 1) * opts.noise;
      msgC0[i] = (rand() * 2 - 1) * opts.noise;
    }
  }
  function rec(grid, msgR, msgC, sweeps, depth) {
    if (puz.work - startWork > budget) throw 'budget';
    const mc = bpSweeps(puz, grid, msgR, msgC, sweeps, opts.damp, opts.reinf || 0);
    if (mc < 0) return null;
    // BP failing to settle after a decimation step means the fixed cells
    // fight the clues; prune instead of exploring flips under a conflict.
    if (depth > 0 && mc > 0.4) return null;
    const unknown = [];
    for (let i = 0; i < area; i++) {
      if (grid[i] < 0) unknown.push([Math.abs(beliefLO(puz, msgR, msgC, i)), i]);
    }
    if (unknown.length === 0) return verifyGrid(puz, grid) ? grid : null;
    unknown.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    let batchSize = Math.max(8, Math.ceil(unknown.length * opts.batchFrac));
    if (unknown[0][0] < 1.5) batchSize = 1;
    batchSize = Math.min(batchSize, unknown.length);
    const batch = unknown.slice(0, batchSize);
    {
      const g2 = Int8Array.from(grid);
      const seeds = [];
      for (const [, cell] of batch) {
        g2[cell] = beliefLO(puz, msgR, msgC, cell) >= 0 ? 1 : 0;
        seeds.push((cell / puz.w) | 0, puz.h + (cell % puz.w));
      }
      if (puz.propagate(g2, seeds)) {
        const res = rec(g2, Float64Array.from(msgR), Float64Array.from(msgC), opts.sweeps, depth + 1);
        if (res) return res;
      }
    }
    {
      const [, cell] = batch[batch.length - 1];
      const g2 = Int8Array.from(grid);
      g2[cell] = beliefLO(puz, msgR, msgC, cell) >= 0 ? 0 : 1;
      if (puz.propagate(g2, [(cell / puz.w) | 0, puz.h + (cell % puz.w)])) {
        const res = rec(g2, Float64Array.from(msgR), Float64Array.from(msgC), opts.sweeps, depth + 1);
        if (res) return res;
      }
    }
    return null;
  }
  try {
    return rec(Int8Array.from(baseGrid), msgR0, msgC0, opts.initSweeps, 0);
  } catch (e) {
    if (e === 'budget') return null;
    throw e;
  }
}

// ---- DFS for small unknown counts -----------------------------------------
function search(puz, grid, budget, mode) {
  const { w, h } = puz;
  const startWork = puz.work;
  function dfs(g) {
    if (puz.work - startWork > budget) throw 'budget';
    let unknown = 0;
    for (let i = 0; i < g.length; i++) if (g[i] < 0) unknown++;
    if (unknown === 0) return g;
    const p = puz.cellProbs(g);
    let best = -1, bestScore = -1;
    if (mode === 1) {
      const lineUnknown = new Int32Array(puz.lines.length);
      for (let li = 0; li < puz.lines.length; li++) {
        const line = puz.lines[li];
        let u = 0;
        for (let i = 0; i < line.n; i++) if (g[line.cells[i]] < 0) u++;
        lineUnknown[li] = u;
      }
      for (let i = 0; i < g.length; i++) {
        if (g[i] >= 0) continue;
        const r = (i / w) | 0, c = i % w;
        const m = Math.min(lineUnknown[r], lineUnknown[h + c]);
        const score = Math.min(p[i], 1 - p[i]) - m * 0.01;
        if (score > bestScore) { bestScore = score; best = i; }
      }
    } else {
      for (let i = 0; i < g.length; i++) {
        if (g[i] >= 0) continue;
        const ent = Math.min(p[i], 1 - p[i]);
        if (ent > bestScore) { bestScore = ent; best = i; }
      }
    }
    const r = (best / w) | 0, c = best % w;
    const first = p[best] >= 0.5 ? 1 : 0;
    for (const v of [first, 1 - first]) {
      const g2 = Int8Array.from(g);
      g2[best] = v;
      if (puz.propagate(g2, [r, h + c])) {
        const res = dfs(g2);
        if (res) return res;
      }
    }
    return null;
  }
  try {
    return dfs(grid);
  } catch (e) {
    if (e === 'budget') return null;
    throw e;
  }
}

// Attempt order mixes families early (large-batch, tiny-batch, noisy,
// reinforced): different families crack different large puzzles, and the
// global work cap means later attempts may never run.
const BP_ATTEMPTS = [
  { damp: 0.4, initSweeps: 35, sweeps: 10, batchFrac: 0.25, noise: 0, salt: 1 },
  { damp: 0.55, initSweeps: 18, sweeps: 4, batchFrac: 0.01, noise: 0, salt: 2 },
  { damp: 0.5, initSweeps: 15, sweeps: 6, batchFrac: 0.06, noise: 1.5, salt: 4 },
  { damp: 0.3, initSweeps: 25, sweeps: 8, batchFrac: 0.12, noise: 0.7, salt: 3, reinf: 0.2 },
  { damp: 0.55, initSweeps: 18, sweeps: 8, batchFrac: 0.1, noise: 0, salt: 2 },
  { damp: 0.35, initSweeps: 30, sweeps: 10, batchFrac: 0.08, noise: 2.0, salt: 6, reinf: 0.15 },
  { damp: 0.45, initSweeps: 22, sweeps: 8, batchFrac: 0.15, noise: 1.0, salt: 5, reinf: 0.1 },
  { damp: 0.3, initSweeps: 25, sweeps: 8, batchFrac: 0.12, noise: 0.7, salt: 3 },
];
// Total BP-decimation work across the whole set, in line solves. Sized so
// the set finishes well inside the 60s wall even on a slower sandbox.
const GLOBAL_WORK_CAP = 340000;

function prepare(job) {
  const puz = new Puzzle(job.w, job.h, job.rowClues, job.colClues);
  const area = job.w * job.h;
  const base = new Int8Array(area).fill(-1);
  const state = { job, puz, base, grid: null, solved: false, attemptIdx: 0, unknown: area };
  if (!puz.propagate(base, puz.allLines())) {
    state.grid = base;
    return state;
  }
  let unknown = 0;
  for (let i = 0; i < area; i++) if (base[i] < 0) unknown++;
  state.unknown = unknown;
  if (unknown === 0) {
    state.grid = base;
    state.solved = true;
  }
  return state;
}

function solveSmall(state) {
  const { puz, base, job } = state;
  const area = job.w * job.h;
  for (const mode of [0, 1]) {
    const res = search(puz, Int8Array.from(base), 60000 + area * 30, mode);
    if (res) {
      state.grid = res;
      state.solved = true;
      return;
    }
  }
  state.grid = base;
}

// One BP-decimation attempt; returns work spent.
function attemptLarge(state, budget) {
  const opts = BP_ATTEMPTS[state.attemptIdx % BP_ATTEMPTS.length];
  state.attemptIdx++;
  const before = state.puz.work;
  const res = bpDecimate(state.puz, state.base, budget, opts);
  if (res) {
    state.grid = res;
    state.solved = true;
  }
  return state.puz.work - before;
}

function fallbackGrid(state) {
  const { puz, base, job } = state;
  const area = job.w * job.h;
  if (state.unknown > 60) {
    // Belief-sign grid from a plain BP run.
    const msgR = new Float64Array(area);
    const msgC = new Float64Array(area);
    bpSweeps(puz, base, msgR, msgC, 35, 0.4);
    const g = Int8Array.from(base);
    for (let i = 0; i < area; i++) if (g[i] < 0) g[i] = beliefLO(puz, msgR, msgC, i) >= 0 ? 1 : 0;
    return g;
  }
  const p = puz.cellProbs(base);
  const g = Int8Array.from(base);
  for (let i = 0; i < area; i++) if (g[i] < 0) g[i] = p[i] >= 0.5 ? 1 : 0;
  return g;
}

function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const parts = s.trim().split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c]));
  return { w, h, rowClues, colClues };
}

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  let ids = [];
  try {
    ids = fs.readdirSync(inDir, { withFileTypes: true })
      .filter((e) => e.isDirectory() && fs.existsSync(path.join(inDir, e.name, 'puzzle.txt')))
      .map((e) => e.name)
      .sort();
  } catch (e) { /* fall through to default ids */ }
  if (ids.length === 0) {
    ids = [];
    for (let i = 1; i <= 10; i++) ids.push('i' + String(i).padStart(3, '0'));
  }
  const jobs = ids.map((id) => {
    const text = fs.readFileSync(path.join(inDir, id, 'puzzle.txt'), 'utf8');
    return { id, ...parsePuzzle(text) };
  });
  // Smallest first, so easy solves are banked before hard ones spend work.
  jobs.sort((a, b) => a.w * a.h - b.w * b.h || (a.id < b.id ? -1 : 1));
  const states = jobs.map(prepare);
  let workSpent = 0;
  // Phase 1: small puzzles by DFS; every large puzzle gets one attempt.
  for (const state of states) {
    if (state.solved || state.grid) continue;
    if (state.unknown <= 60) solveSmall(state);
    else workSpent += attemptLarge(state, 45000);
  }
  // Phase 2: retries for unsolved large puzzles, round-robin, until the
  // global work cap is reached.
  let progress = true;
  while (progress && workSpent < GLOBAL_WORK_CAP) {
    progress = false;
    for (const state of states) {
      if (state.solved || state.unknown <= 60) continue;
      if (state.attemptIdx >= BP_ATTEMPTS.length) continue;
      if (workSpent >= GLOBAL_WORK_CAP) break;
      const budget = Math.min(45000, GLOBAL_WORK_CAP - workSpent);
      workSpent += attemptLarge(state, budget);
      progress = true;
    }
  }
  for (const state of states) {
    const fill = state.solved ? state.grid : fallbackGrid(state);
    let out = '';
    for (let r = 0; r < state.job.h; r++) {
      for (let c = 0; c < state.job.w; c++) out += fill[r * state.job.w + c] === 1 ? '#' : '.';
      out += '\n';
    }
    const dir = path.join(outDir, state.job.id);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'solution.txt'), out);
  }
}

main();
