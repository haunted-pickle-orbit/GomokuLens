const { test } = require('node:test');
const assert = require('node:assert/strict');
const play = require('../play.js');
const lab = require('../lab.js');
const math = require('../review-math.js');
const createRecord = require('../review-record.js');
const game = require('../game-sample.js');
const record = createRecord({ ...play, lab, math });

test('saving midway through the sample preserves all fourteen moves and seven White reports', () => {
  const { history, reports, cursor } = record.unpack(game, true);
  assert.equal(cursor, 2);
  assert.deepEqual(history.map(play.coords), game.moves);
  const payload = record.pack(history, reports, 5);
  assert.equal(payload.format, 'gomokulens-review-v1');
  assert.equal(payload.cursor, 5);
  assert.deepEqual(payload.moves, game.moves);
  assert.equal(payload.turns.length, 7);
  const restored = record.unpack(JSON.parse(JSON.stringify(payload)));
  assert.equal(restored.cursor, 5);
  assert.deepEqual(restored.history, history);
  for (const [i, probe] of game.probes.entries()) {
    const base = 2 * i + 1;
    const row = restored.reports[base];
    assert.equal(restored.reports[base - 1], undefined);
    assert.equal(row.playedBy, 'model');
    assert.equal(row.depth, 3);
    assert.equal(row.prune, true);
    assert.equal(row.model.i, history[base]);
    assert.deepEqual(row.model.probs, probe.probs);
    assert.deepEqual(row.probe, probe);
    assert.deepEqual(row.list, reports[base].list);
  }
  assert.deepEqual(record.pack(restored.history, restored.reports, restored.cursor), payload);
});

test('rebuild searches from each prefix, defer depth four and leave an unanswered Black move intact', () => {
  const calls = [];
  const importer = createRecord({
    ...play,
    lab,
    math,
    search(prefix, depth, prune) {
      calls.push([prefix, depth, prune]);
      return play.search(prefix, depth, prune);
    },
  });
  const history = play.parseRecord('H8 F6 G7 I9 F8 H6 E8');
  const first = play.search(history.slice(0, 1), 2, false);
  assert.equal(first.list[0].i, history[1]);
  const reports = [];
  // Recomputing the model for this search turn recommends G8. The actual move was F6.
  reports[1] = { ...first, playedBy: 'search', probe: game.probes[0] };
  reports[3] = { depth: 4, prune: false, playedBy: 'record' };
  const payload = record.pack(history, reports, history.length);
  assert.equal(payload.turns.length, 3);
  assert.deepEqual(payload.turns[0], {
    depth: 2,
    prune: false,
    playedBy: 'search',
    probe: game.probes[0],
  });
  assert.deepEqual(payload.turns[2], { depth: 3, prune: true, playedBy: 'record', probe: null });
  const restored = importer.unpack(payload);
  assert.equal(restored.cursor, history.length);
  assert.deepEqual(restored.history, history);
  assert.deepEqual(calls, [
    [history.slice(0, 1), 2, false],
    [history.slice(0, 5), 3, true],
  ]);
  const rows = restored.reports;
  assert.deepEqual(rows[1].list, first.list);
  assert.equal(rows[1].playedBy, 'search');
  assert.equal(play.coords(rows[1].model.i), 'G8');
  assert.deepEqual(rows[3], { depth: 4, prune: false, playedBy: 'record' });
  assert.equal(rows[5].model, undefined);
  assert.equal(rows[7], undefined);
  assert.equal(record.unpack({ ...payload, cursor: 0 }).cursor, 0);
});

test('invalid moves, file versions, report counts, cursors and search settings fail import', () => {
  for (const corrupt of [
    (p) => (p.format = 'gomokulens-review-v2'),
    (p) => (p.moves = []),
    (p) => (p.moves = ['H8', 'H8']),
    (p) => (p.moves[1] = 'o15'),
    (p) => (p.moves[0] = 'P1'),
    (p) => (p.moves[1] = 113),
    (p) => (p.moves = Array(226).fill('A1')),
    (p) => (p.moves = 'H8,G8'),
    (p) => delete p.turns,
    (p) => p.turns.pop(),
    (p) => p.turns.push(p.turns[0]),
    (p) => delete p.cursor,
    ...[-1, 3, 1.5, '1'].map((bad) => (p) => (p.cursor = bad)),
    (_, t) => (t.depth = 1),
    (_, t) => (t.depth = 5),
    (_, t) => (t.depth = '3'),
    (_, t) => (t.prune = 0),
    (_, t) => (t.playedBy = 'unknown'),
  ]) {
    const payload = record.pack(play.parseRecord('H8 G8'), [], 1);
    corrupt(payload, payload.turns[0]);
    assert.throws(() => record.unpack(payload), String(corrupt));
  }
  const finished = record.pack(play.parseRecord('A1 A2 B1 B2 C1 C2 D1 D2 E1'), [], 9);
  finished.moves.push('H8');
  assert.throws(() => record.unpack(finished), /finished/);
  assert.throws(() => record.unpack({ ...game, probes: game.probes.slice(1) }, true));
});

test('match the requested heads and reject stale model records or a different played move', () => {
  const probe = game.probes[0];
  const pair = probe.trace.pair;
  const { model, trace } = record.check(probe, ['H8'], pair);
  assert.deepEqual(trace.pair, pair);
  assert.equal(play.coords(model.i), 'G8');
  assert.throws(() => record.check(probe, ['H8'], pair.slice().reverse()), /head mismatch/);
  const payload = record.pack(play.parseRecord('H8 G8'), [], 2);
  payload.turns[0] = { depth: 4, prune: true, probe, playedBy: 'model' };
  assert.equal(record.unpack(payload).reports[1].model.i, model.i);
  assert.throws(() => record.unpack({ ...payload, moves: ['H8', 'H7'] }), /move mismatch/);
  for (const badProbe of [
    game.probes[1],
    { ...probe, opts: probe.opts.slice().reverse() },
    { ...probe, trace: { ...probe.trace, attention: probe.trace.attention.slice(4) } },
  ]) {
    payload.turns[0].probe = badProbe;
    assert.throws(() => record.unpack(payload));
  }
});
