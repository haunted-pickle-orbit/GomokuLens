const { test } = require('node:test');
const assert = require('node:assert/strict');
const samples = require('../samples.js');
const { search } = require('../search.js');
const { parse, shortlist, boardFor, summary, frames } = require('../lab.js');
test('pair metrics use coordinates, transformed hits and a separate opening', () => {
  const report = summary(samples);
  assert.deepEqual(
    report.map((r) => r.hits),
    [3, 0, 2, 3],
  );
  assert.deepEqual(
    report.map((r) => r.flips),
    [4, 2, 3, 4],
  );
  assert.ok(report.every((g) => g.cells[6].correct === null && g.cells[7].correct === null));
  assert.equal(report[0].cells[0].pos, 'J8');
  assert.equal(report[1].cells[0].p, 'I9');
});
test('replay deduplicates identical moves and stops on a win', () => {
  const lines = search(samples[0][1]);
  assert.deepEqual(
    frames(lines, 0, 2).map((f) => [f.i, f.reply]),
    [
      [-1, false],
      [0, false],
      [0, true],
      [2, false],
      [2, true],
    ],
  );
  assert.equal(frames(lines, 2, 2).length, 3);
  assert.equal(frames(search(samples[0][2]), 0, 0).length, 2);
});
test('local shortlist prefers terminal threats and honors boundaries', () => {
  for (const [i, m] of [
    [0, 'J8'],
    [2, 'K7'],
    [4, 'H8'],
  ])
    assert.equal(shortlist(samples[0][i].moves)[0], m);
  const moves = parse('a1 → b1, A2 B2，a3 b3 A4');
  assert.equal(shortlist(moves)[0], 'A5');
  assert.equal(new Set([...moves, ...shortlist(moves)]).size, moves.length + 3);
  assert.throws(() => boardFor(['A1', 'B1']), /turn/);
  assert.throws(() => boardFor(['A1'], ['D4', 'D5', 'A1']), /duplicate/);
  assert.throws(() => boardFor(['A1'], ['P1', 'D5', 'B1']), /coordinates/);
  assert.throws(() => boardFor(moves.concat('B4', 'A5')), /finished/);
});
