// Nonogram solver — original implementation written for this competition.
//
// Method: exact line solving by forward/backward dynamic programming,
// propagation to a fixed point, then depth-first search. Propagation is
// incremental: each search node re-solves only the lines a branch changed.
// At each node the solver branches on the placements of the most constrained
// line (the fewest placements among the lines with the fewest unknown cells),
// falling back to a single cell when that line has too many placements to
// enumerate. Work is budgeted by line solves, never by the clock, so two
// runs produce identical output.
//
// Input: /input/<id>/puzzle.txt — "<width> <height>", then one line of block
// lengths per row (top to bottom), then one per column (left to right); an
// empty clue is the line "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
// A puzzle left unsolved when its budget runs out is still answered with a
// valid-format grid (unknown cells written '.'), so the entry stays complete.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set, in line solves. The program splits it
// between puzzles in proportion to their cell count, so a hard puzzle cannot
// starve the rest of the set. Each puzzle is also capped: the largest
// puzzles are near-hopeless within the wall budget (line solving and
// probing settle almost nothing on them), so their share is bounded to keep
// the whole run well inside the 60 s wall.
const TOTAL_BUDGET = 1200000;
const PER_PUZZLE_CAP = 150000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].split(' ');
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line: string): number[] => {
    const t = line.trim();
    return t === '0' ? [] : t.split(' ').map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Largest line and clue this solver supports (final puzzles are at most
// 70 a side; this leaves ample headroom).
const MAXL = 96;
const MAXK = 72;
const STRIDE = MAXL + 1;

// Exact line solver: forward/backward reachability over block placements.
class LineSolver {
  fwd = new Uint8Array((MAXK + 1) * STRIDE);
  bwd = new Uint8Array((MAXK + 1) * STRIDE);
  emptyPref = new Int32Array(MAXL + 1);
  filledPref = new Int32Array(MAXL + 1);
  diff = new Int32Array(MAXL + 1);
  cnt = new Int32Array((MAXK + 1) * STRIDE);

  // Writes every cell the line's clue forces into `out` (same length as
  // `line`). Returns false when no placement of the blocks fits the line.
  solve(line: Uint8Array, clue: number[], out: Uint8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = STRIDE;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    const diff = this.diff;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    // fwd[j][i]: the first j blocks fit inside the first i cells.
    for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      fwd[j * S] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[j * S + i - 1]) {
          ok = 1;
        } else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (s === 0) {
              if (fwd[(j - 1) * S]) ok = 1;
            } else if (line[s - 1] !== FILLED && fwd[(j - 1) * S + s - 1]) {
              ok = 1;
            }
          }
        }
        fwd[j * S + i] = ok;
      }
    }
    if (!fwd[k * S + L]) return false;
    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * S + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      bwd[j * S + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[j * S + i + 1]) {
          ok = 1;
        } else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (e === L) {
              if (bwd[(j + 1) * S + L]) ok = 1;
            } else if (line[e] !== FILLED && bwd[(j + 1) * S + e + 1]) {
              ok = 1;
            }
          }
        }
        bwd[j * S + i] = ok;
      }
    }
    // Mark every cell some consistent block placement covers.
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = s === 0
          ? fwd[j * S] === 1
          : line[s - 1] !== FILLED && fwd[j * S + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = e === L
          ? bwd[(j + 1) * S + L] === 1
          : line[e] !== FILLED && bwd[(j + 1) * S + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const canFill = run > 0;
      if (line[c] === FILLED) {
        if (!canFill) return false;
        out[c] = FILLED;
        continue;
      }
      let canEmpty = false;
      if (line[c] !== EMPTY) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) {
            canEmpty = true;
            break;
          }
        }
      } else {
        canEmpty = true;
      }
      if (line[c] === EMPTY) {
        if (!canEmpty) return false;
        out[c] = EMPTY;
      } else {
        if (!canFill && !canEmpty) return false;
        out[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
      }
    }
    return true;
  }

  // Number of placements of the blocks consistent with the line, capped at
  // `cap` (returns cap + 1 when there are more). Zero means contradiction.
  count(line: Uint8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const S = STRIDE;
    const cnt = this.cnt;
    const filledPref = this.filledPref;
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const add = (a: number, b: number): number => {
      const s = a + b;
      return s > cap ? cap + 1 : s;
    };
    for (let i = 0; i <= L; i++) cnt[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      cnt[j * S] = 0;
      for (let i = 1; i <= L; i++) {
        let total = line[i - 1] !== FILLED ? cnt[j * S + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) {
            total = add(total, cnt[(j - 1) * S]);
          } else if (line[s - 1] !== FILLED) {
            total = add(total, cnt[(j - 1) * S + s - 1]);
          }
        }
        cnt[j * S + i] = total;
      }
    }
    return cnt[k * S + L];
  }

  // Every placement of the blocks consistent with the line, as arrays of
  // block start positions, in ascending order. Returns null when there are
  // more than `limit` placements.
  enumerate(line: Uint8Array, clue: number[], limit: number): number[][] | null {
    const L = line.length;
    const k = clue.length;
    const filledPref = this.filledPref;
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const placements: number[][] = [];
    const starts: number[] = [];
    const rec = (j: number, pos: number): boolean => {
      if (placements.length > limit) return false;
      if (j === k) {
        // Remaining cells [pos, L) must hold no FILLED cell; pos can be
        // L + 1 when the last block ended exactly at the line's end.
        if (pos > L || filledPref[L] - filledPref[pos] === 0) placements.push(starts.slice());
        return true;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (filledPref[s] - filledPref[pos] > 0) break;
        if (emptyPref[s + len] - emptyPref[s] > 0) continue;
        const e = s + len;
        if (e < L && line[e] === FILLED) continue;
        starts.push(s);
        if (!rec(j + 1, e + 1)) return false;
        starts.pop();
      }
      return true;
    };
    rec(0, 0);
    return placements.length > limit ? null : placements;
  }
}

function clueOf(cells: Uint8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

const PROP_SOLVED = 0;
const PROP_STUCK = 1;
const PROP_CONTRADICTION = 2;

class Solver {
  puzzle: Puzzle;
  width: number;
  height: number;
  budget: number;
  work = 0;
  nodes = 0;
  lineSolver = new LineSolver();
  rowLine: Uint8Array;
  rowOut: Uint8Array;
  colLine: Uint8Array;
  colOut: Uint8Array;
  scratch: Uint8Array;
  candIsRow: boolean[];
  candIndex: number[];
  candUnknown: number[];

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.budget = budget;
    const m = Math.max(puzzle.width, puzzle.height);
    this.rowLine = new Uint8Array(puzzle.width);
    this.rowOut = new Uint8Array(puzzle.width);
    this.colLine = new Uint8Array(puzzle.height);
    this.colOut = new Uint8Array(puzzle.height);
    this.scratch = new Uint8Array(m);
    this.candIsRow = [];
    this.candIndex = [];
    this.candUnknown = [];
  }

  verify(grid: Uint8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (let y = 0; y < H; y++) {
      if (!sameClue(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Uint8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!sameClue(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  // Line solving to a fixed point, re-solving only the lines the dirty
  // flags name (all of them on the first call). Returns PROP_SOLVED,
  // PROP_STUCK or PROP_CONTRADICTION. PROP_STUCK also covers the work
  // budget running out.
  propagate(grid: Uint8Array, rowDirty: Uint8Array, colDirty: Uint8Array): number {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowLine[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return PROP_STUCK;
        if (!this.lineSolver.solve(this.rowLine, rows[y], this.rowOut)) {
          return PROP_CONTRADICTION;
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowLine[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colLine[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return PROP_STUCK;
        if (!this.lineSolver.solve(this.colLine, cols[x], this.colOut)) {
          return PROP_CONTRADICTION;
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colLine[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return PROP_STUCK;
    }
    return this.verify(grid) ? PROP_SOLVED : PROP_CONTRADICTION;
  }

  // Copies one line of the grid into `buf` and returns its unknown count.
  readLine(grid: Uint8Array, isRow: boolean, index: number, buf: Uint8Array): number {
    const { width: W, height: H } = this.puzzle;
    let unknown = 0;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const v = grid[index * W + x];
        buf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
    } else {
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + index];
        buf[y] = v;
        if (v === UNKNOWN) unknown++;
      }
    }
    return unknown;
  }

  // Writes one placement (block starts) over a whole line of the grid.
  applyPlacement(grid: Uint8Array, isRow: boolean, index: number, starts: number[], clue: number[]): void {
    const { width: W } = this.puzzle;
    const len = isRow ? W : this.height;
    const line = new Uint8Array(len).fill(EMPTY);
    for (let j = 0; j < starts.length; j++) {
      for (let c = 0; c < clue[j]; c++) line[starts[j] + c] = FILLED;
    }
    if (isRow) {
      for (let x = 0; x < W; x++) grid[index * W + x] = line[x];
    } else {
      for (let y = 0; y < this.height; y++) grid[y * W + index] = line[y];
    }
  }

  // Tries every placement of the branch line on copies of the grid, with
  // propagation. Returns 'solved' with a solved grid, 'adopt' with the
  // single surviving placement's grid (already at a fixed point), 'changed'
  // when cells every surviving placement agrees on were set in `grid`,
  // 'none' when probing moved nothing, or 'contradiction' when no placement
  // survives. The caller re-propagates after 'changed'.
  probeLine(grid: Uint8Array, isRow: boolean, index: number, clue: number[], line: Uint8Array): { kind: string; grid?: Uint8Array } {
    const { width: W, height: H } = this.puzzle;
    const placements = this.lineSolver.enumerate(line, clue, 64);
    if (placements === null || placements.length < 2) return { kind: 'none' };
    const survivors: Uint8Array[] = [];
    for (const starts of placements) {
      if (this.work >= this.budget) return { kind: 'none' };
      const trial = grid.slice();
      this.applyPlacement(trial, isRow, index, starts, clue);
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      if (isRow) {
        rd[index] = 1;
        cd.fill(1);
      } else {
        cd[index] = 1;
        rd.fill(1);
      }
      const st = this.propagate(trial, rd, cd);
      if (this.work >= this.budget) return { kind: 'none' };
      if (st === PROP_SOLVED) return { kind: 'solved', grid: trial };
      if (st === PROP_STUCK) survivors.push(trial);
    }
    if (survivors.length === 0) return { kind: 'contradiction' };
    if (survivors.length === 1) return { kind: 'adopt', grid: survivors[0] };
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0][i];
      if (v === UNKNOWN) continue;
      let agree = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s][i] !== v) {
          agree = false;
          break;
        }
      }
      if (agree) {
        grid[i] = v;
        changed = true;
      }
    }
    return { kind: changed ? 'changed' : 'none' };
  }

  // Picks the branch line: fewest placements among the 8 lines with the
  // fewest unknown cells. Returns null when the grid is already determined.
  pickLine(grid: Uint8Array): { isRow: boolean; index: number; clue: number[]; count: number; line: Uint8Array } | null {
    const { width: W, height: H, rows, cols } = this.puzzle;
    this.candIsRow.length = 0;
    this.candIndex.length = 0;
    this.candUnknown.length = 0;
    const consider = (isRow: boolean, index: number, n: number): void => {
      if (n === 0) return;
      let pos = this.candUnknown.length;
      for (let i = 0; i < this.candUnknown.length; i++) {
        if (n < this.candUnknown[i]) {
          pos = i;
          break;
        }
      }
      if (pos >= 8 && this.candUnknown.length >= 8) return;
      this.candIsRow.splice(pos, 0, isRow);
      this.candIndex.splice(pos, 0, index);
      this.candUnknown.splice(pos, 0, n);
      if (this.candUnknown.length > 8) {
        this.candUnknown.length = 8;
        this.candIsRow.length = 8;
        this.candIndex.length = 8;
      }
    };
    for (let y = 0; y < H; y++) {
      consider(true, y, this.readLine(grid, true, y, this.scratch));
    }
    for (let x = 0; x < W; x++) {
      consider(false, x, this.readLine(grid, false, x, this.scratch));
    }
    if (this.candUnknown.length === 0) return null;
    let bestIsRow = this.candIsRow[0];
    let bestIndex = this.candIndex[0];
    let bestUnknown = this.candUnknown[0];
    let bestClue: number[] = bestIsRow ? rows[bestIndex] : cols[bestIndex];
    let bestCount = Infinity;
    const lineBuf = new Uint8Array(Math.max(W, H));
    for (let i = 0; i < this.candUnknown.length; i++) {
      const isRow = this.candIsRow[i];
      const index = this.candIndex[i];
      const clue = isRow ? rows[index] : cols[index];
      const len = isRow ? W : H;
      this.readLine(grid, isRow, index, lineBuf);
      const count = this.lineSolver.count(lineBuf.subarray(0, len), clue, 64);
      if (count < bestCount || (count === bestCount && this.candUnknown[i] < bestUnknown)) {
        bestCount = count;
        bestIsRow = isRow;
        bestIndex = index;
        bestUnknown = this.candUnknown[i];
        bestClue = clue;
      }
    }
    const lineLen = bestIsRow ? W : H;
    this.readLine(grid, bestIsRow, bestIndex, lineBuf);
    return {
      isRow: bestIsRow,
      index: bestIndex,
      clue: bestClue,
      count: bestCount,
      line: lineBuf.slice(0, lineLen),
    };
  }

  // Cell probing: for every unknown cell, try both values with seeded
  // propagation. A value that contradicts is ruled out; cells both trials
  // agree on are set. Loops until a full pass moves nothing. Returns
  // PROP_SOLVED, PROP_STUCK or PROP_CONTRADICTION. Mutates `grid`.
  probe(grid: Uint8Array): number {
    const { width: W, height: H } = this.puzzle;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= this.budget) return PROP_STUCK;
        const y = Math.floor(cell / W);
        const x = cell % W;
        const gF = grid.slice();
        gF[cell] = FILLED;
        const rdF = new Uint8Array(H);
        const cdF = new Uint8Array(W);
        rdF[y] = 1;
        cdF[x] = 1;
        const stF = this.propagate(gF, rdF, cdF);
        if (this.work >= this.budget) return PROP_STUCK;
        if (stF === PROP_SOLVED) {
          grid.set(gF);
          return PROP_SOLVED;
        }
        const gE = grid.slice();
        gE[cell] = EMPTY;
        const rdE = new Uint8Array(H);
        const cdE = new Uint8Array(W);
        rdE[y] = 1;
        cdE[x] = 1;
        const stE = this.propagate(gE, rdE, cdE);
        if (this.work >= this.budget) return PROP_STUCK;
        if (stE === PROP_SOLVED) {
          grid.set(gE);
          return PROP_SOLVED;
        }
        if (stF === PROP_CONTRADICTION && stE === PROP_CONTRADICTION) {
          return PROP_CONTRADICTION;
        }
        if (stF === PROP_CONTRADICTION || stE === PROP_CONTRADICTION) {
          grid[cell] = stF === PROP_CONTRADICTION ? EMPTY : FILLED;
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          rd[y] = 1;
          cd[x] = 1;
          const st = this.propagate(grid, rd, cd);
          if (st === PROP_SOLVED) return PROP_SOLVED;
          if (st === PROP_CONTRADICTION) return PROP_CONTRADICTION;
          if (this.work >= this.budget) return PROP_STUCK;
          moved = true;
          continue;
        }
        // Both trials stuck: set the cells they agree on.
        let agree = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const v = gF[i];
          if (v !== UNKNOWN && v === gE[i]) {
            grid[i] = v;
            agree = true;
          }
        }
        if (agree) moved = true;
      }
      if (!moved) return PROP_STUCK;
      const rd = new Uint8Array(H).fill(1);
      const cd = new Uint8Array(W).fill(1);
      const st = this.propagate(grid, rd, cd);
      if (st === PROP_SOLVED) return PROP_SOLVED;
      if (st === PROP_CONTRADICTION) return PROP_CONTRADICTION;
      if (this.work >= this.budget) return PROP_STUCK;
    }
  }

  dfs(grid: Uint8Array, rowDirty: Uint8Array, colDirty: Uint8Array, depth = 0): Uint8Array | null {
    let status = this.propagate(grid, rowDirty, colDirty);
    if (status === PROP_SOLVED) return grid;
    if (status === PROP_CONTRADICTION) return null;
    if (this.work >= this.budget) return null;
    // Cell probing at the root and just below it, where it collapses the
    // search most; deeper nodes rely on placement probing and branching.
    if (depth <= 1) {
      const pst = this.probe(grid);
      if (pst === PROP_SOLVED) return grid;
      if (pst === PROP_CONTRADICTION) return null;
      if (this.work >= this.budget) return null;
    }
    this.nodes++;
    const { width: W, height: H, rows, cols } = this.puzzle;
    // Placement probing on the most constrained line, while it moves cells.
    for (;;) {
      if (this.work >= this.budget) return null;
      const pick = this.pickLine(grid);
      if (pick === null || pick.count < 2 || pick.count > 24) break;
      const probed = this.probeLine(grid, pick.isRow, pick.index, pick.clue, pick.line);
      if (probed.kind === 'solved') return probed.grid ?? null;
      if (probed.kind === 'contradiction') return null;
      if (probed.kind === 'adopt') {
        // The survivor is already at a fixed point; continue probing it.
        grid.set(probed.grid as Uint8Array);
        continue;
      }
      if (probed.kind === 'changed') {
        const rd = new Uint8Array(H).fill(1);
        const cd = new Uint8Array(W).fill(1);
        status = this.propagate(grid, rd, cd);
        if (status === PROP_SOLVED) return grid;
        if (status === PROP_CONTRADICTION) return null;
        if (this.work >= this.budget) return null;
        continue;
      }
      break;
    }
    // Branch on the most constrained line's placements, else one cell.
    const pick = this.pickLine(grid);
    if (pick === null) return null;
    if (pick.count >= 2 && pick.count <= 64) {
      const placements = this.lineSolver.enumerate(pick.line, pick.clue, 64);
      if (placements !== null) {
        for (const starts of placements) {
          const g = grid.slice();
          this.applyPlacement(g, pick.isRow, pick.index, starts, pick.clue);
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          if (pick.isRow) {
            rd[pick.index] = 1;
            cd.fill(1);
          } else {
            cd[pick.index] = 1;
            rd.fill(1);
          }
          const r = this.dfs(g, rd, cd, depth + 1);
          if (r !== null) return r;
          if (this.work >= this.budget) return null;
        }
        return null;
      }
    }
    // Single-cell branch on the first unknown cell of that line.
    let cell = -1;
    if (pick.isRow) {
      for (let x = 0; x < W; x++) {
        if (grid[pick.index * W + x] === UNKNOWN) {
          cell = pick.index * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + pick.index] === UNKNOWN) {
          cell = y * W + pick.index;
          break;
        }
      }
    }
    if (cell < 0) return null;
    const cy = Math.floor(cell / W);
    const cx = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      rd[cy] = 1;
      cd[cx] = 1;
      const r = this.dfs(g, rd, cd, depth + 1);
      if (r !== null) return r;
      if (this.work >= this.budget) return null;
    }
    return null;
  }

  solve(): { grid: Uint8Array; solved: boolean } {
    const grid = new Uint8Array(this.width * this.height);
    const rd = new Uint8Array(this.height).fill(1);
    const cd = new Uint8Array(this.width).fill(1);
    const r = this.dfs(grid, rd, cd);
    if (r !== null) return { grid: r, solved: true };
    return { grid, solved: false };
  }
}

function gridText(puzzle: Puzzle, grid: Uint8Array): string {
  const { width: W, height: H } = puzzle;
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) {
      const v = grid[y * W + x];
      line += v === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

export { LineSolver, Solver, parsePuzzle, clueOf, UNKNOWN, FILLED, EMPTY };

const isMain = process.argv[1] !== undefined && process.argv[1].endsWith('main.ts');
if (isMain) {
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT).sort();
const puzzles: { id: string; puzzle: Puzzle }[] = [];
for (const id of ids) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  puzzles.push({ id, puzzle: parsePuzzle(text) });
}
const totalCells = puzzles.reduce((a, p) => a + p.puzzle.width * p.puzzle.height, 0);
for (const { id, puzzle } of puzzles) {
  const cells = puzzle.width * puzzle.height;
  const budget = Math.min(
    PER_PUZZLE_CAP,
    Math.max(5000, Math.floor((TOTAL_BUDGET * cells) / totalCells)),
  );
  const solver = new Solver(puzzle, budget);
  const { grid } = solver.solve();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
}
