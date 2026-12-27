const { test } = require('node:test');
const assert = require('node:assert/strict');
const { decode, read } = require('../review-math.js');
const { shortlist } = require('../lab.js');
const { attention } = require('../qkv-math.js');

test('replay every recorded White move and cross-check both heads against full causal QK', () => {
  const { moves, probes } = require('../game-sample.js');
  assert.equal(moves.length, 14);
  assert.equal(probes.length, 7);
  for (const [i, data] of probes.entries()) {
    const prefix = moves.slice(0, 2 * i + 1);
    const opts = shortlist(prefix);
    const pick = data.probs.indexOf(Math.max(...data.probs));
    assert.equal(moves[2 * i + 1], opts[pick]);
    const trace = decode(data, prefix, opts);
    const { n, width, rows, pair } = trace;
    assert.deepEqual([trace.layers, trace.heads, width, ...pair], [28, 16, 128, 210, 211]);
    for (const [which, row] of rows.entries()) {
      const q = new Float32Array(n * width);
      q.set(row.q, (n - 1) * width);
      const { scores, weights } = attention({ n, width, q, k: row.k });
      const output = new Float64Array(width);
      for (let j = 0; j < n; j++) {
        const p = read(trace, which, j);
        const offset = (n - 1) * n + j;
        assert.equal(p.score, scores[offset]);
        assert.ok(Math.abs(p.weight - weights[offset]) < 3e-6);
        assert.equal(p.weight, trace.attention[pair[which] * n + j]);
        for (let t = 0; t < width; t++) output[t] += p.contribution[t];
      }
      assert.deepEqual(output, read(trace, which, 0).output);
    }
  }
});

test('all seven turns align the live trace, both full atlases, joint trials and sweeps', () => {
  const { probes } = require('../game-sample.js');
  const atlasMath = require('../atlas-math.js');
  const pairsMath = require('../pairs-math.js');
  const sweepMath = require('../sweep-math.js');
  const qkv = require('../qkv-math.js');
  const { heads } = require('../pairs-data.js');
  function close(a, b, eps = 1e-6) {
    assert.equal(a.length, b.length);
    for (let j = 0; j < a.length; j++) assert.ok(Math.abs(a[j] - b[j]) <= eps);
  }
  for (const [i, probe] of probes.entries()) {
    const entries = require('../deep-' + (i + 1) * 2 + '.js');
    const prompts = entries.map((e) => e.sample);
    const [a, b, c] = probe.opts;
    assert.equal(entries.length, 2);
    assert.deepEqual(prompts[0].ids, probe.ids);
    close(prompts[0].probs, probe.probs);
    assert.deepEqual(
      prompts.map((s) => s.opts),
      [
        [a, b, c],
        [b, c, a],
      ],
    );
    const { runs } = atlasMath.analyze(
      { layers: 28, heads: 16, runs: entries.map((e) => e.atlas) },
      prompts,
    );
    const pairs = pairsMath.analyze({ heads, runs: entries.map((e) => e.pairs) }, prompts, runs);
    assert.equal(pairs.all.length, 132);
    const trace = decode(probe, probe.moves, probe.opts);
    const [first, second] = trace.pair;
    close(runs[0][first].probs, trace.probs[0]);
    close(runs[0][second].probs, trace.probs[1]);
    close(pairs.get(0, first, second).probs, trace.probs[2]);
    for (const { attention: row, k } of runs[0])
      close(row, trace.attention.subarray(k * trace.n, (k + 1) * trace.n));
    for (const [j, entry] of entries.entries()) {
      const { sample } = entry;
      assert.deepEqual(sample.moves, probe.moves);
      for (const head of [3, 4]) {
        const points = sweepMath.forMove(entry, head).points;
        close(points[0].probs, runs[j][13 * 16 + head - 1].probs);
        for (const [layerIndex, layer] of sample.layers.entries()) {
          const vectors = qkv.decode(sample.qkv, sample, layerIndex, head);
          const weights = qkv.attention(vectors).weights.subarray(-vectors.n);
          close(weights, runs[j][(layer - 1) * 16 + head - 1].attention, 3e-6);
        }
      }
    }
  }
});

function pack(values) {
  const bytes = Buffer.alloc(values.length * 4);
  values.forEach((x, i) => bytes.writeFloatLE(x, i * 4));
  return bytes.toString('base64');
}

function fixture() {
  const probe = structuredClone(require('../samples.js')[0][0]);
  const row = { k: pack([1, 2, 3, 1]), v: pack([3, -6, 5, 12]) };
  return {
    ...probe,
    modelType: 'causal',
    ids: [7, 8],
    tokens: [probe.prompt.slice(0, 5), probe.prompt.slice(5)],
    logits: [1000, 0, 0],
    probs: [1, 0, 0],
    layers: [1, 2, 3],
    heads: 2,
    attn: [
      [0.5, 0.5],
      [0.25, 0.75],
      [0.75, 0.25],
    ],
    trace: {
      layers: 3,
      heads: 2,
      width: 2,
      pair: [5, 0],
      probs: [
        [0.6, 0.3, 0.1],
        [0.1, 0.7, 0.2],
        [0.1, 0.1, 0.8],
      ],
      attention: pack([1, 0, 0, 1, 0, 1, 0.5, 0.5, 1, 0, 0.5, 0.5]),
      rows: [
        { ...row, q: pack([1, 2]) },
        { ...row, q: pack([-1000, 1000]) },
      ],
    },
  };
}

test('two unsorted heads, shared K/V, stable softmax, products and weighted output', () => {
  const data = fixture();
  const before = structuredClone(data);
  const t = decode(data, data.moves, data.opts);
  assert.deepEqual([t.n, t.layers, t.heads, t.width], [2, 3, 2, 2]);
  assert.deepEqual(t.pair, [5, 0]);
  assert.deepEqual(t.probs, data.trace.probs);
  assert.ok(t.attention instanceof Float32Array);
  assert.equal(t.rows[0].k, t.rows[1].k);
  assert.equal(t.rows[0].v, t.rows[1].v);
  const a = read(t, 0, 1);
  assert.deepEqual(a.q, Float32Array.of(1, 2));
  assert.deepEqual(a.k, Float32Array.of(3, 1));
  assert.deepEqual(a.v, Float32Array.of(5, 12));
  assert.deepEqual(a.products, Float64Array.of(3, 2));
  assert.equal(a.dot, 5);
  assert.equal(a.score, 5 / Math.sqrt(2));
  assert.equal(a.weight, 0.5);
  assert.deepEqual(a.weights, Float32Array.of(0.5, 0.5));
  assert.deepEqual(a.contribution, Float64Array.of(2.5, 6));
  assert.deepEqual(a.output, Float64Array.of(4, 3));
  const b = read(t, 1, 0);
  assert.equal(b.weight, 1);
  assert.deepEqual(b.output, Float64Array.of(3, -6));
  assert.equal(read(t, 1, 1).weight, 0);
  assert.deepEqual(data, before);
  for (const x of [-1, 2, 0.5, '1', Infinity, NaN]) {
    assert.throws(() => read(t, x, 0), RangeError);
    assert.throws(() => read(t, 0, x), RangeError);
  }
});

test('1024 positions with independent K and V only require the last query per head', () => {
  const d = fixture();
  const n = 1024;
  d.ids = Array.from({ length: n }, (_, i) => i);
  d.tokens = Array(n).fill('');
  d.tokens[n - 1] = d.prompt;
  d.attn = Array.from({ length: 3 }, () => Array(n).fill(1 / n));
  d.trace.attention = pack(Array(6 * n).fill(1 / n));
  for (const [i, row] of d.trace.rows.entries()) {
    row.k = pack(Array(2 * n).fill(i));
    row.v = pack(Array(2 * n).fill(i + 1));
  }
  const t = decode(d, d.moves, d.opts);
  assert.equal(t.attention.length, 6 * n);
  assert.equal(t.rows[1].q.length, 2);
  assert.equal(t.rows[1].k.length, 2 * n);
  assert.equal(read(t, 0, n - 1).weight, 1 / n);
  assert.deepEqual(read(t, 1, n - 1).output, Float64Array.of(2, 2));
  d.ids.push(12);
  d.tokens.push('');
  assert.throws(() => decode(d, d.moves, d.opts), /probe metadata/);
});

test('reject stale responses, mixed prompts, invalid distributions, sizes and vectors', () => {
  const d = fixture();
  assert.throws(() => decode(d, d.moves.toReversed(), d.opts));
  assert.throws(() => decode(d, d.moves, d.opts.toReversed()));
  for (const corrupt of [
    (p) => p.moves.pop(),
    (p) => p.opts.reverse(),
    (p) => (p.prompt += '?'),
    (p) => p.tokens.reverse(),
    (p) => delete p.tokens[0],
    (p) => (p.ids[0] = -1),
    (p) => (p.answerIds[0] = p.answerIds[1]),
    (p) => (p.dim = 0),
    (p) => (p.modelType = 'unknown'),
    (p) => p.vectors[0].pop(),
    (p) => (p.vectors[1][0] = NaN),
    (p) => (p.logits[0] = Infinity),
    (p) => p.probs.reverse(),
    (p) => p.attn[1].reverse(),
    (p) => p.layers.reverse(),
    (p) => p.heads++,
    (p) => delete p.trace,
    (p) => (p.traceSkipped = 'token_limit'),
    (_, t) => t.pair.reverse(),
    (_, t) => (t.pair = [0, 0]),
    (_, t) => (t.pair = [0, 6]),
    (_, t) => (t.pair = [-1, 5]),
    (_, t) => (t.pair = [0.5, 0]),
    (_, t) => (t.width = 0),
    (_, t) => (t.width = 1025),
    (_, t) => (t.layers = 2 ** 32),
    (_, t) => t.probs.pop(),
    (_, t) => (t.probs[0] = [0.8, 0.2, 0.1]),
    (_, t) => (t.probs[1] = [0.5, 0.6, -0.1]),
    (_, t) => (t.probs[2] = [1, 0, NaN]),
    (_, t) => (t.attention = t.attention.slice(4)),
    (_, t) => (t.attention = '!' + t.attention.slice(1)),
    (_, t) => (t.attention = pack(Array(12).fill(0))),
    (_, t) => t.rows.pop(),
    (_, t) => (t.rows[0].q = pack([NaN, 1])),
    (_, t) => (t.rows[0].k = pack([3, 3, 3, 1])),
    (_, t) => (t.rows[1].v = pack([Infinity, 1, 2, 3])),
    (_, t) => (t.rows[1].q = pack([1, 2, 3, 4])),
    (_, t) => (t.rows[1].k = pack([1, 2])),
  ]) {
    const p = fixture();
    corrupt(p, p.trace);
    assert.throws(() => decode(p, d.moves, d.opts), String(corrupt));
  }
});
