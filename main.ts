// nonogram solver: divide and concur (difference map) over exact per-line
// projections, with restarts and a bounded, deterministic iteration budget.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Puzzle = { W: number; H: number; rows: number[][]; cols: number[][] };

const num = (l: string): number[] => {
  const t = l.trim();
  return t === '0' || t === '' ? [] : t.split(' ').map(Number);
};

function parse(file: string): Puzzle {
  const lines = readFileSync(file, 'utf8').split('\n');
  const [W, H] = lines[0].trim().split(' ').map(Number);
  return { W, H, rows: lines.slice(1, 1 + H).map(num), cols: lines.slice(1 + H, 1 + H + W).map(num) };
}

// Nearest binary line to real w under squared distance among the lines `clue` allows.
// Maximising sum_{filled i}(2 w_i - 1) is the same problem; a block DP solves it.
function projLine(w: Float64Array, clue: number[], L: number, out: Uint8Array, dp: Float64Array, ch: Int8Array): void {
  const k = clue.length, S = L + 1;
  const pref = projLine.prefp || (projLine.prefp = new Float64Array(4096));
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + 2 * w[i] - 1;
  for (let i = 0; i <= L; i++) dp[i] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * S, prev = (j - 1) * S;
    for (let i = 0; i <= L; i++) {
      let best = i > 0 ? dp[base + i - 1] : -1e18;
      let how = 0;
      const s = i - len;
      if (s >= 0) {
        const rest = j === 1 ? 0 : s >= 1 ? dp[prev + s - 1] : -1e18;
        if (rest > -1e17 && rest + pref[i] - pref[s] > best) { best = rest + pref[i] - pref[s]; how = 1; }
      }
      dp[base + i] = best;
      ch[base + i] = how;
    }
  }
  for (let i = 0; i < L; i++) out[i] = 0;
  let i = L;
  for (let j = k; j >= 1; j--) {
    while (i > 0 && ch[j * S + i] === 0) i--;
    if (i <= 0) break;
    const len = clue[j - 1], s = i - len;
    for (let t = s; t < i; t++) out[t] = 1;
    i = s - 1;
  }
}

function verify(p: Puzzle, g: Uint8Array): boolean {
  const { W, H, rows, cols } = p;
  const ok = (cl: number[], xs: number[]): boolean => {
    const out: number[] = [];
    let run = 0;
    for (const c of xs) { if (c) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out.length === cl.length && out.every((v, i) => v === cl[i]);
  };
  const line: number[] = new Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = g[y * W + x];
    if (!ok(rows[y], line.slice(0, W))) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    if (!ok(cols[x], line.slice(0, H))) return false;
  }
  return true;
}

// A difference-map run: `cap` iterations at most; the grid when it verifies, else null.
function attempt(p: Puzzle, cap: number, beta: number, weight: number, init: number): Uint8Array | null {
  const { W, H, rows, cols } = p;
  const N = W * H, S = Math.max(W, H) + 1;
  const dp = new Float64Array((S + 1) * (S + 1));
  const ch = new Int8Array((S + 1) * (S + 1));
  const buf = new Float64Array(S), out = new Uint8Array(S);
  const projRows = (src: Float64Array, dst: Float64Array): void => {
    for (let y = 0; y < H; y++) {
      const b = y * W;
      for (let x = 0; x < W; x++) buf[x] = src[b + x];
      projLine(buf, rows[y], W, out, dp, ch);
      for (let x = 0; x < W; x++) dst[b + x] = out[x];
    }
  };
  const projCols = (src: Float64Array, dst: Float64Array): void => {
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) buf[y] = src[y * W + x];
      projLine(buf, cols[x], H, out, dp, ch);
      for (let y = 0; y < H; y++) dst[y * W + x] = out[y];
    }
  };
  const A = new Float64Array(N), C = new Float64Array(N);
  if (init < 0) {
    let s = ((-init * 2654435761) >>> 0) || 1;
    for (let i = 0; i < N; i++) {
      s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
      const v = s / 4294967296;
      A[i] = v; C[i] = v;
    }
  } else {
    A.fill(init); C.fill(init);
  }
  const M = new Float64Array(N), Y = new Float64Array(N), P = new Float64Array(N);
  for (let it = 0; it < cap; it++) {
    for (let i = 0; i < N; i++) M[i] = weight * A[i] + (1 - weight) * C[i];
    for (let i = 0; i < N; i++) Y[i] = 2 * M[i] - A[i];
    projRows(Y, P);
    for (let i = 0; i < N; i++) A[i] += beta * (P[i] - M[i]);
    for (let i = 0; i < N; i++) Y[i] = 2 * M[i] - C[i];
    projCols(Y, P);
    for (let i = 0; i < N; i++) C[i] += beta * (P[i] - M[i]);
    if ((it & 15) === 15 || it === cap - 1) {
      const g = new Uint8Array(N);
      for (let i = 0; i < N; i++) g[i] = A[i] + C[i] >= 1 ? 1 : 0;
      if (verify(p, g)) return g;
    }
  }
  return null;
}

function transpose(p: Puzzle): Puzzle {
  return { W: p.H, H: p.W, rows: p.cols, cols: p.rows };
}

// [beta, weight, init, transposed]
const CONFIG: number[][] = [
  [0.5, 0.5, 0.5, 0],
  [0.5, 0.5, 0, 1],
  [0.5, 0.5, -1, 0],
  [0.5, 0.65, 0.5, 1],
  [0.4, 0.5, -2, 0],
  [0.6, 0.5, 0.5, 1],
  [0.5, 0.35, -3, 0],
  [0.45, 0.55, -4, 1],
];
const FIRST_CAP = Number(process.env.NGRAM_FIRST ?? 1200);
const RETRY_CAP = Number(process.env.NGRAM_RETRY ?? 2600);
const TOTAL_ITERS = Number(process.env.NGRAM_TOTAL ?? 18000);

function solveOne(p: Puzzle, cfg: number[], cap: number): Uint8Array | null {
  const q = cfg[3] ? transpose(p) : p;
  const g = attempt(q, cap, cfg[0], cfg[1], cfg[2]);
  if (!g || !cfg[3]) return g;
  const W = p.W, H = p.H, r = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) r[y * W + x] = g[x * H + y];
  return r;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: Puzzle[] = [];
  const done: (Uint8Array | null)[] = [];
  for (const id of ids) {
    puzzles.push(parse(join(I, id, 'puzzle.txt')));
    done.push(null);
  }
  let left = TOTAL_ITERS;
  const cap1 = Math.min(FIRST_CAP, left);
  for (let k = 0; k < ids.length; k++) {
    if (left <= 0) break;
    const cap = Math.min(cap1, left);
    done[k] = solveOne(puzzles[k], CONFIG[0], cap);
    left -= cap;
  }
  for (let c = 1; c < CONFIG.length && left > 200; c++) {
    for (let k = 0; k < ids.length && left > 200; k++) {
      if (done[k]) continue;
      const cap = Math.min(RETRY_CAP, left);
      done[k] = solveOne(puzzles[k], CONFIG[c], cap);
      left -= cap;
    }
  }
  if (process.env.NGRAM_DEBUG) console.error('left', left, 'solved', done.filter(Boolean).length);
  for (let k = 0; k < ids.length; k++) {
    const p = puzzles[k], g = done[k];
    let out = '';
    for (let y = 0; y < p.H; y++) {
      let row = '';
      for (let x = 0; x < p.W; x++) row += g && g[y * p.W + x] ? '#' : '.';
      out += row + '\n';
    }
    mkdirSync(join(O, ids[k]), { recursive: true });
    writeFileSync(join(O, ids[k], 'solution.txt'), out);
  }
}

main();
