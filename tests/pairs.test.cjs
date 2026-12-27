const { test } = require('node:test');
const assert = require('node:assert/strict');
const { analyze } = require('../pairs-math.js');
const samples = require('../samples.js')[0];
const data = require('../pairs-data.js');
const { runs } = require('../atlas-math.js').analyze(require('../atlas-data.js'), samples);

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) <= 1e-12, actual + ' differs from ' + expected);
}

test('all 528 captures match their upper-triangle logits, prompt and two single-head choices', () => {
  const pairs = analyze(data, samples, runs);
  assert.deepEqual(data.heads, [1, 21, 36, 51, 82, 106, 151, 184, 210, 211, 319, 434]);
  assert.equal(pairs.all.length, 528);
  const counts = { joint: 0, restore: 0, stable: 0, other: 0 };
  for (const [n, { index, a, b, ...item }] of pairs.all.entries()) {
    const i = data.heads.indexOf(a),
      j = data.heads.indexOf(b);
    assert.ok(i >= 0 && j > i);
    assert.equal(index, Math.floor(n / 66));
    // The first i rows contain 11 + 10 + ... + (12 - i) entries.
    assert.equal(n % 66, (i * (23 - i)) / 2 + j - i - 1);
    assert.deepEqual(pairs.get(index, a, b), item);
    assert.deepEqual(pairs.get(index, b, a), item);
    const scores = data.runs[index].logits[n % 66];
    const mass = scores.map(Math.exp);
    const z = mass[0] + mass[1] + mass[2];
    const baseline = samples[index].probs;
    const base = baseline.indexOf(Math.max(...baseline));
    for (let m = 0; m < 3; m++) close(item.probs[m], mass[m] / z);
    const tv = mass.reduce((s, x, m) => s + Math.abs(x / z - baseline[m]), 0) / 2;
    close(item.tv, tv);
    assert.equal(item.pick, scores.indexOf(Math.max(...scores)));
    assert.equal(item.changed, item.pick !== base);
    const same = runs[index][a].pick === base && runs[index][b].pick === base;
    const kind = same ? (item.changed ? 'joint' : 'stable') : item.changed ? 'other' : 'restore';
    assert.equal(item.kind, kind);
    counts[kind]++;
  }
  assert.deepEqual(counts, { joint: 8, restore: 47, stable: 306, other: 167 });
});

test('two-ply search confirms a missed block, a newly selected win and a restored win', () => {
  const { search, WIN } = require('../search.js');
  const { get } = analyze(data, samples, runs);
  for (const [index, a, b, kind, moves] of [
    [5, 51, 210, 'joint', ['H8', 'H8', 'H8', 'I8']],
    [2, 21, 82, 'joint', ['F8', 'F8', 'F8', 'K7']],
    [3, 21, 151, 'restore', ['K7', 'K7', 'J8', 'K7']],
  ]) {
    const row = runs[index];
    const pair = get(index, a, b);
    const choices = [row[a].base, row[a].pick, row[b].pick, pair.pick];
    const board = search(samples[index]);
    assert.equal(pair.kind, kind);
    assert.deepEqual(
      choices.map((i) => board[i].s),
      moves,
    );
    if (index === 5) {
      assert.ok(board[row[a].base].v > -WIN);
      assert.equal(board[pair.pick].reply, 'H8');
      assert.equal(board[pair.pick].v, -WIN);
    } else {
      assert.notEqual(board[row[b].pick].now, WIN);
      assert.equal(board[pair.pick].now, WIN);
    }
  }
});

test('a turn exposes exactly 66 pairs per measured order and agrees with the live trace', () => {
  const captures = require('../deep-2.js');
  const baseline = require('../game-sample.js').probes[0];
  const [a, b] = baseline.trace.pair;
  for (const count of [1, 2]) {
    const rows = captures.slice(0, count);
    const prompts = rows.map((e) => e.sample);
    const atlas = { layers: 28, heads: 16, runs: rows.map((e) => e.atlas) };
    const singles = require('../atlas-math.js').analyze(atlas, prompts).runs;
    const measured = { heads: data.heads, runs: rows.map((e) => e.pairs) };
    const { get, all } = analyze(measured, prompts, singles);
    assert.equal(all.length, 66 * count);
    assert.equal(get(count, a, b), null);
    for (let j = 0; j < 3; j++)
      assert.ok(Math.abs(get(0, b, a).probs[j] - baseline.trace.probs[2][j]) < 1e-6);
    assert.throws(() => analyze(measured, prompts, runs.slice(0, count)));
    if (count === 2) assert.throws(() => analyze(measured, prompts.toReversed(), singles));
  }
});

test('synthetic extreme scores, tie, restoration, and both endpoint head IDs', () => {
  const fixture = structuredClone(data);
  fixture.heads[0] = 0;
  fixture.heads[11] = 447;
  const prompts = samples.map(({ ids, opts }) => ({ ids, opts, probs: [1, 0, 0] }));
  const singles = runs.map((row) =>
    row.map(({ k, layer, head }) => ({
      k,
      layer,
      head,
      base: 0,
      pick: 0,
      changed: false,
      probs: [1, 0, 0],
      tv: 0,
    })),
  );
  Object.assign(singles[0][51], { pick: 1, probs: [0, 1, 0], tv: 1, changed: true });
  const logits = fixture.runs[0].logits;
  logits[0] = [-1000, 1000, -1000];
  logits[1] = [1000, 1000, -1000];
  logits[2] = [1000, -1000, -1000];
  logits[21] = [-1000, -1000, 1000];
  const before = structuredClone(fixture);
  const { get } = analyze(fixture, prompts, singles);
  assert.deepEqual(get(0, 0, 21), {
    probs: [0, 1, 0],
    pick: 1,
    changed: true,
    kind: 'joint',
    tv: 1,
  });
  assert.deepEqual(get(0, 0, 36), {
    probs: [0.5, 0.5, 0],
    pick: 0,
    changed: false,
    kind: 'stable',
    tv: 0.5,
  });
  assert.deepEqual(get(0, 0, 51), {
    probs: [1, 0, 0],
    pick: 0,
    changed: false,
    kind: 'restore',
    tv: 0,
  });
  assert.deepEqual(get(0, 36, 51), {
    probs: [0, 0, 1],
    pick: 2,
    changed: true,
    kind: 'other',
    tv: 1,
  });
  assert.ok(get(7, 447, 0));
  assert.deepEqual(fixture, before);
});

test('self-pairs, unmeasured heads, invalid prompts and invalid key aliases never return scores', () => {
  const { get } = analyze(data, samples, runs);
  for (const [i, a, b] of [
    [0, 1, 1],
    [0, 0, 21],
    [0, 447, 21],
    [0, 0, 469],
    [0, -1, 917],
    [0, 1.01, 21],
    [0, '1', 21],
    [0, 1, NaN],
    [0, null, 1],
    [-1, 1, 21],
    [8, 1, 21],
    [0.5, 1, 21],
    ['0', 1, 21],
  ])
    assert.equal(get(i, a, b), null);
});

test('reject mixed prompts, malformed scores, and mismatched single-head measurements', () => {
  for (const corrupt of [
    (d) => d.heads.pop(),
    (d) => d.heads.reverse(),
    (d) => (d.heads[0] = d.heads[1]),
    (d) => (d.heads[0] = -1),
    (d) => (d.heads[11] = 448),
    (d) => (d.heads[1] = 1.5),
    (d) => d.runs.pop(),
    (d) => delete d.runs[0],
    (_, r) => r.ids.pop(),
    (_, r) => r.ids[0]++,
    (_, r) => r.opts.reverse(),
    (_, r) => r.logits.pop(),
    (_, r) => delete r.logits[5],
    (_, r) => r.logits[1].pop(),
    (_, r) => delete r.logits[1][2],
    (_, r) => (r.logits[1][2] = Infinity),
    (_, r) => (r.logits[1][2] = NaN),
    (_, r, s) => (s.probs = [1, 1, 0]),
    (_, r, s) => (s.probs = [-1, 1, 1]),
    (_, r, s) => (s.opts[1] = r.opts[1] = r.opts[0]),
    (_, r, s, row) => row.pop(),
    (_, r, s, row) => delete row[21],
    (_, r, s, row) => row[21].k++,
    (_, r, s, row) => row[21].head++,
    (_, r, s, row) => (row[21].changed = !row[21].changed),
    (_, r, s, row) => row[21].base++,
    (_, r, s, row) => row[21].pick++,
    (_, r, s, row) => (row[21].tv += 0.01),
    (_, r, s, row) => (row[21].probs = [1, 1, 1]),
  ]) {
    const fixture = structuredClone(data);
    const prompts = samples.slice(),
      singles = runs.slice();
    prompts[0] = structuredClone(samples[0]);
    singles[0] = runs[0].slice();
    singles[0][21] = { ...runs[0][21] };
    corrupt(fixture, fixture.runs[0], prompts[0], singles[0]);
    assert.throws(() => analyze(fixture, prompts, singles), String(corrupt));
  }
});
