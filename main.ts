// nonogram solver: exact line DP to a fixed point, full probing, then a bounded
// depth-first search. Budgets are counted in line solves (work), never time, so
// two runs on one set write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

class Solver {
  W: number; H: number; R: number[][]; C: number[][];
  S: number;
  fwd: Uint8Array; bwd: Uint8Array;
  ep: Int32Array; fp: Int32Array; mark: Int32Array; canE: Uint8Array;
  rb: Uint8Array; ro: Uint8Array; cb: Uint8Array; co: Uint8Array;
  q: Int32Array; inR: Uint8Array; inC: Uint8Array;
  work = 0;
  cap = Infinity;
  sol: Uint8Array | null = null;

  constructor(W: number, H: number, R: number[][], C: number[][]) {
    this.W = W; this.H = H; this.R = R; this.C = C;
    const S = Math.max(W, H) + 2;
    this.S = S;
    this.fwd = new Uint8Array(S * S);
    this.bwd = new Uint8Array(S * S);
    this.ep = new Int32Array(S);
    this.fp = new Int32Array(S);
    this.mark = new Int32Array(S);
    this.canE = new Uint8Array(S);
    this.rb = new Uint8Array(S); this.ro = new Uint8Array(S);
    this.cb = new Uint8Array(S); this.co = new Uint8Array(S);
    this.q = new Int32Array(W * H + W + H + 16);
    this.inR = new Uint8Array(H); this.inC = new Uint8Array(W);
  }

  // One line solved exactly: `out` gets every cell all fitting arrangements agree on.
  line(cells: Uint8Array, clue: number[], L: number, out: Uint8Array): boolean {
    this.work++;
    const S = this.S, k = clue.length;
    const ep = this.ep, fp = this.fp, fwd = this.fwd, bwd = this.bwd;
    let e = 0, f = 0;
    ep[0] = 0; fp[0] = 0;
    for (let i = 0; i < L; i++) {
      const c = cells[i];
      if (c === E) e++;
      else if (c === F) f++;
      ep[i + 1] = e; fp[i + 1] = f;
    }
    for (let i = 0; i <= L; i++) fwd[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * S, prev = (j - 1) * S;
      for (let i = 0; i <= L; i++) {
        let ok = 0;
        if (i > 0 && fwd[base + i - 1] && cells[i - 1] !== F) ok = 1;
        const s = i - len;
        if (!ok && s >= 0 && ep[i] - ep[s] === 0) {
          if (j === 1) ok = fwd[s];
          else ok = s >= 1 && cells[s - 1] !== F && fwd[prev + s - 1] ? 1 : 0;
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * S + L]) return false;
    const bk = k * S;
    for (let i = 0; i <= L; i++) bwd[bk + i] = fp[L] - fp[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * S, next = (j + 1) * S;
      for (let i = L; i >= 0; i--) {
        let ok = 0;
        if (i < L && bwd[base + i + 1] && cells[i] !== F) ok = 1;
        const e2 = i + len;
        if (!ok && e2 <= L && ep[e2] - ep[i] === 0) {
          if (j === k - 1) ok = bwd[bk + e2];
          else ok = e2 < L && cells[e2] !== F && bwd[next + e2 + 1] ? 1 : 0;
        }
        bwd[base + i] = ok;
      }
    }
    const canE = this.canE, mark = this.mark;
    for (let i = 0; i < L; i++) canE[i] = 0;
    for (let j = 0; j <= k; j++) {
      const base = j * S;
      for (let i = 0; i < L; i++) {
        if (cells[i] !== F && fwd[base + i] && bwd[base + i + 1]) canE[i] = 1;
      }
    }
    for (let i = 0; i <= L; i++) mark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j], base = j * S, next = (j + 1) * S;
      for (let s = 0; s + len <= L; s++) {
        if (ep[s + len] - ep[s] !== 0) continue;
        const left = j === 0
          ? fwd[s]
          : s >= 1 && cells[s - 1] !== F && fwd[base + s - 1] ? 1 : 0;
        if (!left) continue;
        const e2 = s + len;
        const right = j === k - 1
          ? bwd[bk + e2]
          : e2 < L && cells[e2] !== F && bwd[next + e2 + 1] ? 1 : 0;
        if (!right) continue;
        mark[s]++; mark[e2]--;
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += mark[i];
      const cf = run > 0, ce = canE[i] === 1;
      if (!cf && !ce) return false;
      out[i] = cf && ce ? U : cf ? F : E;
    }
    return true;
  }

  // Line solving to a fixed point from the dirty cell (-1 = everything).
  propagate(grid: Uint8Array, dirty: number): boolean {
    const W = this.W, H = this.H, q = this.q, inR = this.inR, inC = this.inC;
    const rb = this.rb, ro = this.ro, cb = this.cb, co = this.co;
    for (let i = 0; i < H; i++) inR[i] = 0;
    for (let i = 0; i < W; i++) inC[i] = 0;
    let qh = 0, qt = 0;
    if (dirty < 0) {
      for (let y = 0; y < H; y++) { inR[y] = 1; q[qt++] = y; }
      for (let x = 0; x < W; x++) { inC[x] = 1; q[qt++] = H + x; }
    } else {
      const y = (dirty / W) | 0, x = dirty % W;
      inR[y] = 1; q[qt++] = y;
      inC[x] = 1; q[qt++] = H + x;
    }
    while (qh < qt) {
      const item = q[qh++];
      if (item < H) {
        const y = item, base = y * W;
        inR[y] = 0;
        for (let x = 0; x < W; x++) rb[x] = grid[base + x];
        if (!this.line(rb, this.R[y], W, ro)) return false;
        for (let x = 0; x < W; x++) {
          const v = ro[x];
          if (v !== rb[x]) {
            grid[base + x] = v;
            if (!inC[x]) { inC[x] = 1; q[qt++] = H + x; }
          }
        }
      } else {
        const x = item - H;
        inC[x] = 0;
        for (let y = 0; y < H; y++) cb[y] = grid[y * W + x];
        if (!this.line(cb, this.C[x], H, co)) return false;
        for (let y = 0; y < H; y++) {
          const v = co[y];
          if (v !== cb[y]) {
            grid[y * W + x] = v;
            if (!inR[y]) { inR[y] = 1; q[qt++] = y; }
          }
        }
      }
    }
    return true;
  }

  // Probing: try each unknown cell both ways; a value that contradicts is ruled out and
  // the cells both trials agree on are set. Stops at `limit` work from the start.
  probe(grid: Uint8Array, limit: number): boolean {
    const start = this.work;
    let moved = true;
    while (moved) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== U) continue;
        if (this.work - start > limit || this.work > this.cap) return true;
        const g1 = grid.slice();
        g1[cell] = F;
        if (!this.propagate(g1, cell)) {
          grid[cell] = E;
          if (!this.propagate(grid, cell)) return false;
          moved = true;
          continue;
        }
        const g2 = grid.slice();
        g2[cell] = E;
        if (!this.propagate(g2, cell)) {
          grid[cell] = F;
          if (!this.propagate(grid, cell)) return false;
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && g1[i] === g2[i] && g1[i] !== U) {
            grid[i] = g1[i];
            changed = true;
          }
        }
        if (changed) {
          if (!this.propagate(grid, -1)) return false;
          moved = true;
        }
      }
    }
    return true;
  }

  search(grid: Uint8Array, depth: number, limit: number): boolean {
    if (this.work > limit || this.work > this.cap) return false;
    if (depth > 4000) return false;
    const W = this.W, H = this.H;
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] === U) { n++; if (first < 0) first = base + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    if (best < 0) { this.sol = grid; return true; }
    for (let pass = 0; pass < 2; pass++) {
      const g = grid.slice();
      g[best] = pass === 0 ? F : E;
      if (this.propagate(g, best) && this.search(g, depth + 1, limit)) return true;
      if (this.work > limit) return false;
    }
    return false;
  }

  // Returns the solved grid when found; otherwise the most settled grid, never null.
  run(probeBudget: number, dfsBudget: number): Uint8Array {
    const grid = new Uint8Array(this.W * this.H);
    if (!this.propagate(grid, -1)) return grid;
    if (!this.probe(grid, probeBudget)) return grid;
    if (this.search(grid, 0, this.work + dfsBudget)) return this.sol!;
    return grid;
  }
}

function clue(l: string): number[] {
  const t = l.trim();
  return t === '0' || t === '' ? [] : t.split(' ').map(Number);
}

// The generator's tiers fix each index's size: 1-4 are at most 30 a side, 5-6 40 to 50,
// 7-10 60 to 70. Work is shared by that shape: small puzzles settle at once, the middle
// two take probing (and a little search), the largest do not yield to this solver at all.
const PROBE_CAP = [30000, 30000, 30000, 30000, 200000, 200000, 10000, 10000, 10000, 10000];
const DFS_CAP = [30000, 30000, 30000, 30000, 130000, 130000, 10000, 10000, 10000, 10000];
const WORK_TOTAL = 400000;

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let left = WORK_TOTAL;
  for (let k = 0; k < ids.length; k++) {
    const id = ids[k];
    const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
    const [W, H] = lines[0].trim().split(' ').map(Number);
    const R = lines.slice(1, 1 + H).map(clue);
    const C = lines.slice(1 + H, 1 + H + W).map(clue);
    const s = new Solver(W, H, R, C);
    s.cap = s.work + left;
    const p = Math.min(PROBE_CAP[k] ?? 24000, left);
    const grid = s.run(p, Math.min(DFS_CAP[k] ?? 0, left));
    left = s.cap - s.work;
    const g = s.sol ?? grid;
    let out = '';
    for (let y = 0; y < H; y++) {
      let row = '';
      for (let x = 0; x < W; x++) row += g[y * W + x] === F ? '#' : '.';
      out += row + '\n';
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out);
  }
}

main();
