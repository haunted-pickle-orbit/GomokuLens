const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { series, forMove } = require('../sweep-math.js');
const { decode, attention, read } = require('../qkv-math.js');
const samples = require('../samples.js');

function closeVector(actual, expected, tolerance) {
  assert.equal(actual.length, expected.length);
  actual.forEach((x, i) =>
    assert.ok(Math.abs(x - expected[i]) <= tolerance, x + ' differs from ' + expected[i]),
  );
}

test('all seven White turns reproduce the recorded QKV vectors and intervention endpoints', () => {
  const records = [2, 4, 6, 8, 10, 12, 14].flatMap((turn) => {
    const orders = require('../deep-' + turn + '.js');
    assert.equal(orders.length, 2);
    assert.ok(orders.every(({ sample }) => sample.moves.length + 1 === turn));
    return orders;
  });
  for (const record of records) {
    const { sample, atlas } = record;
    for (const head of [3, 4]) {
      const { points, output } = forMove(record, head);
      assert.equal(points.length, 21);
      closeVector(points[20].logits, sample.logits, 1e-4);
      closeVector(points[20].probs, sample.probs, 1e-5);
      closeVector(points[0].logits, atlas.logits[13 * sample.heads + head - 1], 1e-4);
      const vectors = decode(sample.qkv, sample, sample.layers.indexOf(14), head);
      const last = read(vectors, attention(vectors), vectors.n - 1, 0);
      closeVector(output, last.output, 1e-5);
    }
  }
  const first = records[0];
  assert.throws(() => forMove({ ...first, sample: records[1].sample }, 3), /mismatch/);
  assert.throws(() => forMove({ ...first, sample: samples[0][0] }, 3), /mismatch/);
  assert.throws(() => forMove(first, 2), RangeError);
  const wrong = { ...first.sample, logits: [1, 2, 3] };
  assert.throws(() => forMove({ ...first, sample: wrong }, 4), /Full-strength/);
});

function fixture() {
  const scale = Array.from({ length: 21 }, (_, i) => i * 5);
  const output = Array(128).fill(0);
  output[4] = -2;
  output[5] = 2;
  const probs = scale.map((_, i) =>
    i === 0
      ? [0.4, 0.4, 0.2]
      : i < 6
        ? [0.2, 0.7, 0.1]
        : i < 20
          ? [0.1, 0.1, 0.8]
          : [0.6, 0.3, 0.1],
  );
  const logits = probs.map((row) => row.map((v) => 1000 + Math.log(v)));
  const runs = samples[0].map(({ ids, opts }) => ({
    ids: ids.slice(),
    opts: opts.slice(),
    h3: { output, logits, probs },
  }));
  return { layer: 14, scale, runs };
}

test('synthetic reversals preserve every sampled interval in decreasing retention order', () => {
  const data = fixture();
  const original = structuredClone(data);
  const { points, output, flips, peak } = series(data, samples[0][0], 0, 3);
  assert.deepEqual(
    points.map((p) => p.scale),
    data.scale,
  );
  assert.deepEqual(flips, [19, 5, 0]);
  assert.deepEqual(
    [0, 1, 5, 6, 19, 20].map((i) => points[i].pick),
    [0, 1, 1, 2, 2, 0],
  );
  assert.equal(peak, 4);
  const same = fixture();
  same.runs[0].h3.logits.fill([0, 0, 0]);
  same.runs[0].h3.probs.fill([1 / 3, 1 / 3, 1 / 3]);
  assert.deepEqual(series(same, samples[0][0], 0, 3).flips, []);
  points[0].probs[1] = 0;
  points[0].logits[1] = 0;
  output[4] = 0;
  assert.deepEqual(data, original);
});

test('synthetic records reject mismatched prompts, invalid layouts and inconsistent softmax', () => {
  const sample = samples[0][0];
  for (const i of [-1, 0.5, 8]) assert.throws(() => series(fixture(), sample, i, 3), RangeError);
  for (const h of [2, '3', 5]) assert.throws(() => series(fixture(), sample, 0, h), RangeError);
  for (const corrupt of [
    (d) => (d.layer = 13),
    (d) => d.scale.pop(),
    (d) => (d.scale[6] = 32),
    (d) => d.runs.pop(),
    (_, run) => (run.ids[0] += 1),
    (_, run) => run.opts.reverse(),
    (_, run) => delete run.h3,
    (_, run) => run.h3.output.pop(),
    (_, run) => delete run.h3.output[1],
    (_, run) => (run.h3.output[9] = NaN),
    (_, run) => run.h3.logits.pop(),
    (_, run) => (run.h3.logits[0][2] = Infinity),
    (_, run) => (run.h3.logits[1] = [0, 1, 2]),
    (_, run) => (run.h3.probs[2] = [0.4, 0.6]),
    (_, run) => (run.h3.probs[3] = [-0.1, 0.7, 0.4]),
    (_, run) => (run.h3.probs[4] = [0.1, 0.2, 0.3]),
  ]) {
    const data = fixture();
    corrupt(data, data.runs[0]);
    assert.throws(() => series(data, sample, 0, 3));
  }
});

test('336 recorded points reproduce baseline, H3 ablation, and last-token outputs from QKV', () => {
  const data = require('../sweep-data.js');
  assert.equal(data.runs.length, 8);
  for (const [i, sample] of samples[0].entries()) {
    const name = String(i).padStart(2, '0') + '.js';
    const text = readFileSync(join(__dirname, '..', 'qkv-data', name), 'utf8').trim();
    const capture = JSON.parse(text.slice(text.indexOf('{'), -2));
    for (const head of [3, 4]) {
      const { points, flips, output, peak } = series(data, sample, i, head);
      const vectors = decode(capture, sample, sample.layers.indexOf(14), head);
      const last = read(vectors, attention(vectors), vectors.n - 1, 0);
      closeVector(output, last.output, 3e-6);
      assert.equal(Math.abs(output[peak]), Math.max(...output.map(Math.abs)));

      assert.equal(points.length, 21);
      points.forEach(({ scale, pick, probs, logits }, t) => {
        assert.equal(scale, 5 * t);
        assert.equal(pick, probs.indexOf(Math.max(...probs)));
        assert.equal(pick, logits.indexOf(Math.max(...logits)));
        if (t < 20) assert.equal(flips.includes(t), pick !== points[t + 1].pick);
      });
      const endpoints = [[20, sample]];
      if (head === 3) endpoints.push([0, samples[3][i]]);
      for (const [t, reference] of endpoints) {
        closeVector(points[t].logits, reference.logits, 1e-4);
        closeVector(points[t].probs, reference.probs, 1e-5);
        assert.equal(points[t].pick, reference.probs.indexOf(Math.max(...reference.probs)));
      }
    }
  }
});
