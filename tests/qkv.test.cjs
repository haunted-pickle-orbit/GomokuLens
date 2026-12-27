const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { decode, attention, read } = require('../qkv-math.js');
const samples = require('../samples.js').flat();

const records = samples.map((_, index) => {
  const name = String(index).padStart(2, '0') + '.js';
  const text = readFileSync(join(__dirname, '..', 'qkv-data', name), 'utf8').trim();
  const prefix = `GomokuQKVData(${index},`;
  assert.ok(text.startsWith(prefix) && text.endsWith(');'), name);
  return JSON.parse(text.slice(prefix.length, -2));
});

function close(actual, expected, tolerance = 1e-11) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} differs from ${expected}`);
}

test('all 32 files match the probe tokens and use two queries per shared KV head', () => {
  assert.equal(records.length, 32);
  records.forEach((record, i) => {
    assert.deepEqual(record.ids, samples[i].ids);
    assert.deepEqual(record.layers, [1, 14, 28]);
    assert.deepEqual(record.heads, [3, 4]);
    assert.equal(record.data.length, 3);
    for (const layer of [0, 1, 2]) {
      const a = decode(record, samples[i], layer, 3);
      const b = decode(record, samples[i], layer, 4);
      assert.equal(a.kvHead, 2);
      assert.equal(b.kvHead, 2);
      assert.equal(a.width, 128);
      assert.equal(a.n, samples[i].tokens.length);
      assert.ok(a.q.some((v, t) => v !== b.q[t]));
      assert.deepEqual(a.k, b.k);
      assert.deepEqual(a.v, b.v);
    }
  });
});

test('each causal row agrees with direct scaled dot products, softmax and weighted values', () => {
  records.forEach((record, index) => {
    for (const layer of [0, 1, 2])
      for (const head of [3, 4]) {
        const vectors = decode(record, samples[index], layer, head);
        const { n, width, q, k, v } = vectors;
        const a = attention(vectors);
        for (let i = 0; i < n; i++) {
          const exps = [];
          let denominator = 0,
            sum = 0;
          for (let j = 0; j < n; j++) {
            const pos = i * n + j;
            if (j > i) {
              assert.equal(a.scores[pos], -Infinity);
              assert.equal(a.weights[pos], 0);
              continue;
            }
            let dot = 0;
            for (let t = width - 1; t >= 0; t--) dot += q[i * width + t] * k[j * width + t];
            const scaled = dot / Math.sqrt(width);
            close(a.scores[pos], scaled);
            exps[j] = Math.exp(scaled);
            denominator += exps[j];
            sum += a.weights[pos];
          }
          close(sum, 1);
          for (let j = 0; j <= i; j++) close(a.weights[i * n + j], exps[j] / denominator);
          const pos = Math.floor(i / 2);
          const row = read(vectors, a, i, pos);
          const t = (i + head) % width;
          let weighted = 0;
          for (let j = 0; j <= i; j++) weighted += exps[j] * v[j * width + t];
          close(row.output[t], weighted / denominator);
          close(row.contribution[t], row.weight * v[pos * width + t]);
          close(row.products[t], q[i * width + t] * k[pos * width + t]);
          close(
            row.dot,
            row.products.reduce((sum, x) => sum + x, 0),
          );
          close(row.score, row.dot / Math.sqrt(width));
          assert.equal(row.masked, false);
          assert.deepEqual(row.sent, row.output);
        }
      }
  });
});

test('final query matches Qwen3 eager attention and the input to o_proj on CUDA', () => {
  // Probe 00, float32 PyTorch forward. The browser accumulates in float64.
  // Layer, head, key offset, attention weight, output offset, output component.
  const reference = [
    [1, 3, 68, 0.600055397, 97, 0.441647589],
    [1, 4, 69, 0.962251246, 97, 0.748391092],
    [14, 3, 55, 0.270645857, 96, -1.625225902],
    [14, 4, 0, 0.310219973, 63, -1.186632395],
    [28, 3, 0, 0.998039782, 44, -1.779129505],
    [28, 4, 0, 0.993516684, 44, -1.805251122],
  ];
  for (const [layer, head, j, weight, t, output] of reference) {
    const v = decode(records[0], samples[0], samples[0].layers.indexOf(layer), head);
    const row = read(v, attention(v), v.n - 1, j);
    close(row.weight, weight, 3e-6);
    close(row.output[t], output, 3e-6);
  }
});

test('H3 ablation leaves QKV intact through L14, zeroes only the sent vector and changes L28', () => {
  for (let i = 0; i < 8; i++) {
    const original = records[i],
      ablated = records[i + 24];
    for (const field of ['q3', 'q4', 'k', 'v']) {
      for (const layer of [0, 1])
        assert.ok(original.data[layer][field] === ablated.data[layer][field]);
      assert.ok(original.data[2][field] !== ablated.data[2][field]);
    }
    const vectors = decode(ablated, samples[i + 24], 1, 3);
    const a = attention(vectors);
    for (let r = 0; r < vectors.n; r++) {
      const before = read(vectors, a, r, 0);
      const after = read(vectors, a, r, 0, true);
      assert.deepEqual(after.weights, before.weights);
      assert.deepEqual(after.output, before.output);
      assert.ok(after.output.some((x) => x !== 0));
      assert.ok(after.sent.every((x) => x === 0));
    }
  }
});

test('large scores remain stable and a future key contributes nothing', () => {
  const v = {
    n: 2,
    width: 1,
    q: Float32Array.of(1000, 1000),
    k: Float32Array.of(1, 1),
    v: Float32Array.of(2, 8),
  };
  const a = attention(v);
  assert.deepEqual([...a.weights], [1, 0, 0.5, 0.5]);
  const future = read(v, a, 0, 1);
  assert.equal(future.masked, true);
  assert.equal(future.weight, 0);
  assert.equal(future.score, -Infinity);
  assert.equal(future.contribution[0], 0);
  assert.equal(future.output[0], 2);
  assert.equal(read(v, a, 1, 0).output[0], 5);
  for (const [i, j] of [
    [-1, 0],
    [0, 2],
    [1.5, 1],
  ])
    assert.throws(() => read(v, a, i, j), RangeError);
});

test('wrong prompt, missing heads, invalid sizes, truncated bytes and non-finite values fail', () => {
  const sample = samples[0],
    record = records[0];
  for (const changes of [
    { ids: samples[1].ids },
    { layers: [2, 14, 28] },
    { heads: [4] },
    { width: 0 },
    { width: 1025 },
    { width: 1.5 },
    { kvHead: null },
    { kvHead: 0 },
    { kvHead: 3 },
  ])
    assert.throws(() => decode({ ...record, ...changes }, sample, 0, 3));
  assert.throws(() => decode(record, sample, 0, 5));
  const corrupt = (field) =>
    decode({ ...record, data: [{ ...record.data[0], ...field }] }, sample, 0, 3);
  const bytes = Buffer.from(record.data[0].v, 'base64');
  assert.throws(() => corrupt({ q3: '' }));
  assert.throws(() => corrupt({ k: bytes.subarray(1).toString('base64') }));
  for (const value of [Infinity, -Infinity, NaN]) {
    bytes.writeFloatLE(value, bytes.length - 4);
    assert.throws(() => corrupt({ v: bytes.toString('base64') }));
  }
});
