const {test} = require('node:test');
const assert = require('node:assert/strict');
const {search, outcome, coords, lines} = require('../play.js');
const moves = s => s.split(' ').map(t => t.charCodeAt(0)-65 + 15*(+t.slice(1)-1));

test('15x15 windows and freestyle wins, including a six-stone line', () => {
  assert.equal(lines.length, 572);
  assert.equal(outcome(moves('A1 A2 B1 B2 C1 C2 D1 D2 F1 H3 E1')).winner, -1);
  assert.equal(outcome(moves('A1 B1 A2 B2 A3 B3 A4 B4 C4 B5')).winner, 1);
  assert.equal(outcome(moves('A5 B5 B4 C4 C3 D3 D2 B2 E1')).winner, -1);
  assert.equal(outcome(moves('O1 H8 A2 G7 B2 F6 C2 E5 D2')), null);
});

test('forced blocks, immediate wins and state validation', () => {
  const plays = [
    ['F8 E8 G8 G7 H8 H7 I8','J8'],
    ['F7 G7 G8 H7 H8 I7 I8 J7 H9','K7'],
    ['F6 G8 G7 H9 I9 J9 J10','H8']
  ];
  for (const [s, expected] of plays) {
    const h = moves(s);
    for (const d of [2,3,4]) {
      const top = search(h,d).list[0];
      assert.equal(coords(top.i), expected);
      assert.equal(new Set([...h,...top.path]).size, h.length + top.path.length);
    }
  }
  assert.throws(() => search(moves('H8 H9')));
  assert.throws(() => search(moves('A1 A2 B1 B2 C1 C2 D1 D2 E1')));
});

test('alpha-beta and exhaustive minimax agree within the same 12-move frontier', () => {
  for (const h of [[112], moves('F8 E8 G8 G7 H8 H7 I8'), moves('F6 G8 G7 H9 I9 J9 J10')]) {
    for (const d of [2,3,4]) {
      const plain = search(h,d,false), ab = search(h,d,true);
      assert.deepEqual(ab.list, plain.list);
      assert.equal(plain.cuts, 0);
      if (d > 2) {
        assert.ok(ab.nodes < plain.nodes);
        assert.ok(ab.cuts > 0);
      }
    }
  }
});
