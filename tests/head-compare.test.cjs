const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { decode, attention, read, compare } = require('../qkv-math.js');
const samples = require('../samples.js').flat();

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-11, actual + ' differs from ' + expected);
}

function gapIndex(x, y) {
  const gaps = x.map((value, k) => Math.abs(value - y[k]));
  return gaps.indexOf(Math.max(...gaps));
}

test('signed contributions, sent outputs and key exclusion agree across all captured row pairs', () => {
  assert.equal(samples.length, 32);
  samples.forEach((sample, index) => {
    const path = join(__dirname, '..', 'qkv-data', String(index).padStart(2, '0') + '.js');
    const text = readFileSync(path, 'utf8').trim();
    const record = JSON.parse(text.slice(text.indexOf('{'), -2));
    for (const layer of [0, 1, 2]) {
      const v3 = decode(record, sample, layer, 3);
      const v4 = decode(record, sample, layer, 4);
      const m3 = attention(v3),
        m4 = attention(v4);
      const ablated = index >= 24 && sample.layers[layer] === 14;
      for (let i = 0; i < v3.n; i++) {
        const dim = (index * 71 + i * 17 + layer * 61) % v3.width;
        const a = read(v3, m3, i, 0, ablated),
          b = read(v4, m4, i, 0);
        assert.equal(a.values, v3.v);
        assert.equal(b.scores.buffer, m4.scores.buffer);
        const j = gapIndex(a.weights, b.weights);
        const { rows, h3, h4, peak, biggest } = compare({ a, b, j, dim });
        assert.equal(peak, gapIndex(a.output, b.output));
        assert.equal(biggest, j);
        assert.equal(rows.length, v3.n);
        for (let k = 0; k < v3.n; k++) {
          const r = rows[k],
            p = i * v3.n + k;
          assert.equal(r.k, k);
          assert.equal(r.masked, k > i);
          assert.equal(r.value, v3.v[k * v3.width + dim]);
          assert.equal(r.w3, m3.weights[p]);
          assert.equal(r.w4, m4.weights[p]);
          close(r.c3, r.w3 * r.value);
          close(r.c4, r.w4 * r.value);
        }
        for (const [head, result, field] of [
          [a, h3, 'c3'],
          [b, h4, 'c4'],
        ]) {
          let mass = 0,
            numerator = 0,
            positive = 0,
            negative = 0;
          for (const row of rows) {
            const x = row[field];
            positive += Math.max(0, x);
            negative += Math.min(0, x);
            if (row.k !== j) {
              // Independent reference using the original (already normalized) weights.
              mass += head.weights[row.k];
              numerator += x;
            }
          }
          close(result.positive, positive);
          close(result.negative, negative);
          close(result.positive + result.negative, head.output[dim]);
          close(result.output, head.output[dim]);
          close(result.sent, ablated && head === a ? 0 : head.output[dim]);
          if (i === 0) {
            assert.equal(result.without, null);
            assert.equal(result.delta, null);
          } else {
            close(result.without, numerator / mass);
            close(result.delta, result.without - result.output);
          }
        }
      }
    }
  });
});

test('exclusion is stable when the selected key absorbs all representable mass', () => {
  const v = {
    n: 3,
    width: 1,
    q: Float32Array.of(1000, 1000, 1000),
    k: Float32Array.of(4, 2, 2),
    v: Float32Array.of(7, -8, 4),
  };
  const a = read(v, attention(v), 2, 0);
  assert.deepEqual([...a.weights], [1, 0, 0]);
  const { h3, h4, biggest } = compare({ a, b: a, j: 0, dim: 0 });
  assert.equal(biggest, 0);
  assert.deepEqual(h3, { positive: 7, negative: 0, output: 7, sent: 7, without: -2, delta: -9 });
  assert.deepEqual(h3, h4);
});

test('removing a future key has no effect, and removing the sole visible key is undefined', () => {
  const v = {
    n: 2,
    width: 2,
    q: Float32Array.of(1, 1, 1, 1),
    k: Float32Array.of(1, 1, 1, 1),
    v: Float32Array.of(-4, 3, -5, 7),
  };
  const a = read(v, attention(v), 0, 0, true);
  const b = read(v, attention(v), 0, 0);
  const { rows, h3, peak, biggest } = compare({ a, b, j: 1, dim: 0 });
  assert.equal(peak, 0);
  assert.equal(biggest, 0);
  assert.deepEqual(rows[1], { k: 1, value: -5, w3: 0, w4: 0, c3: 0, c4: 0, masked: true });
  assert.deepEqual(h3, { positive: 0, negative: -4, output: -4, sent: 0, without: -4, delta: 0 });
  const only = compare({ a, b, j: 0, dim: 1 });
  assert.equal(only.h3.without, null);
  assert.equal(only.h4.delta, null);
});

test('reject inconsistent query rows, values or indices', () => {
  const v = {
    n: 2,
    width: 1,
    q: Float32Array.of(1, 1),
    k: Float32Array.of(1, 1),
    v: Float32Array.of(2, 3),
  };
  const m = attention(v);
  const a = read(v, m, 0, 0);
  const inspect = (changes) => compare({ a, b: a, j: 0, dim: 0, ...changes });
  assert.throws(() => inspect({ b: read(v, m, 1, 0) }), /row/);
  assert.throws(() => inspect({ b: { ...a, values: Float32Array.of(2, 5) } }), /values/);
  for (const changes of [{ j: -1 }, { j: 2 }, { j: 0.5 }, { dim: -1 }, { dim: 1 }, { dim: 0.5 }])
    assert.throws(() => inspect(changes), RangeError);
});
