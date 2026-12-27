const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { analyze } = require('../atlas-math.js');
const { decode, attention } = require('../qkv-math.js');

function close(x, y, eps = 1e-12) {
  assert.ok(Math.abs(x - y) <= eps, x + ' differs from ' + y);
}

function closeVector(xs, ys, eps) {
  assert.equal(xs.length, ys.length);
  xs.forEach((x, i) => close(x, ys[i], eps));
}

function synthetic() {
  const samples = Array.from({ length: 8 }, (_, i) => ({
    ids: [40, i],
    opts: ['A1', 'B2', 'C3'],
    probs: [1, 0, 0],
  }));
  const bytes = Buffer.alloc(448 * 2 * 4);
  for (let k = 0; k < 448; k++) {
    bytes.writeFloatLE(k / 512, k * 8);
    bytes.writeFloatLE(1 - k / 512, k * 8 + 4);
  }
  const runs = samples.map(({ ids, opts }) => ({
    ids: ids.slice(),
    opts: opts.slice(),
    logits: Array.from({ length: 448 }, () => [1000, -1000, -1000]),
    attention: bytes.toString('base64'),
  }));
  return { samples, data: { layers: 28, heads: 16, runs } };
}

test('stable softmax, exact TV, ties and first maximum across eight inputs', () => {
  const { data, samples } = synthetic();
  for (const [i, r] of data.runs.entries()) {
    r.logits[1] = [-1000, 1000, -1000];
    r.logits[2] = i === 1 || i === 3 ? [-1000, -1000, 1000] : [1000, 1000, -1000];
  }
  const before = structuredClone(data);
  const { runs, summary } = analyze(data, samples);
  assert.deepEqual(summary[0], { k: 0, layer: 1, head: 1, mean: 0, flips: 0, max: 0, peak: 0 });
  assert.deepEqual(summary[1], { k: 1, layer: 1, head: 2, mean: 1, flips: 8, max: 1, peak: 0 });
  assert.deepEqual(summary[2], { k: 2, layer: 1, head: 3, mean: 0.625, flips: 2, max: 1, peak: 1 });
  assert.deepEqual(runs[0][2].probs, [0.5, 0.5, 0]);
  assert.equal(runs[0][2].pick, 0);
  assert.equal(runs[1][2].pick, 2);
  assert.equal(runs[7][447].layer, 28);
  assert.equal(runs[7][447].head, 16);
  assert.deepEqual(runs[7][447].attention, Float32Array.of(447 / 512, 1 - 447 / 512));
  assert.deepEqual(before, data);
});

test('reject malformed captures, mixed prompts and broken attention rows', () => {
  for (const corrupt of [
    (d) => d.layers--,
    (d) => d.heads--,
    (d) => d.runs.pop(),
    (d) => delete d.runs[0],
    (_, r) => r.ids.reverse(),
    (_, r) => r.ids.push(8),
    (_, r) => r.opts.reverse(),
    (_, r) => r.logits.pop(),
    (_, r) => delete r.logits[0],
    (_, r) => r.logits[1].pop(),
    (_, r) => delete r.logits[5][0],
    (_, r) => (r.logits[0][1] = Infinity),
    (_, r) => (r.attention = r.attention.slice(2)),
    (_, r) => (r.attention = '@' + r.attention.slice(1)),
    (_, r, s) => (s[0].probs = [0.4, 0.4, 0.4]),
    (_, r, s) => (s[0].probs = [0, 1.1, -0.1]),
    (_, r, s) => (s[0].opts[1] = r.opts[1] = 'A1'),
    ...[NaN, Infinity, -0.1, 1.1, 0].map((x) => (_, r) => {
      const bytes = Buffer.from(r.attention, 'base64');
      bytes.writeFloatLE(x, bytes.length - 4);
      r.attention = bytes.toString('base64');
    }),
  ]) {
    const { data, samples } = synthetic();
    corrupt(data, data.runs[0], samples);
    assert.throws(() => analyze(data, samples), String(corrupt));
  }
});

test('all 3,584 ablations agree with logits, sample-wise TV and summary reductions', () => {
  const samples = require('../samples.js')[0];
  const data = require('../atlas-data.js');
  const { runs, summary } = analyze(data, samples);
  assert.equal(runs.length, 8);
  assert.equal(summary.length, 448);
  runs.forEach((run, i) => {
    assert.equal(run.length, 448);
    const sample = samples[i];
    run.forEach((item, k) => {
      assert.equal(item.k, k);
      assert.equal((item.layer - 1) * 16 + item.head - 1, k);
      const scores = data.runs[i].logits[k];
      const mass = scores.map(Math.exp);
      const z = mass[0] + mass[1] + mass[2];
      closeVector(
        item.probs,
        mass.map((x) => x / z),
      );
      assert.equal(item.pick, scores.indexOf(Math.max(...scores)));
      assert.equal(item.base, sample.probs.indexOf(Math.max(...sample.probs)));
      assert.equal(item.changed, item.pick !== item.base);
      const distances = item.probs.map((p, j) => Math.abs(p - sample.probs[j]));
      close(item.tv, (distances[0] + distances[1] + distances[2]) / 2);
      assert.ok(item.tv >= 0 && item.tv <= 1);
      assert.ok(item.attention instanceof Float32Array);
      assert.equal(item.attention.length, sample.ids.length);
      close(
        item.attention.reduce((s, x) => s + x, 0),
        1,
        1e-6,
      );
    });
  });
  summary.forEach((item, k) => {
    const values = runs.map((r) => r[k].tv);
    assert.equal(item.k, k);
    assert.equal(item.flips, runs.filter((r) => r[k].changed).length);
    close(item.mean, values.reduce((s, x) => s + x, 0) / 8);
    assert.equal(item.max, Math.max(...values));
    assert.equal(item.peak, values.indexOf(item.max));
  });
});

test('one or two orders at one game turn never use unrelated reference inputs', () => {
  const captures = require('../deep-2.js');
  const baseline = require('../game-sample.js').probes[0];
  assert.equal(captures[0].atlas.attention, baseline.trace.attention);
  for (const count of [1, 2]) {
    const entries = captures.slice(0, count);
    const data = { layers: 28, heads: 16, runs: entries.map((e) => e.atlas) };
    const samples = entries.map((e) => e.sample);
    const { runs, summary } = analyze(data, samples);
    assert.equal(runs.length, count);
    assert.equal(summary.length, 448);
    for (const stat of summary) {
      const shifts = runs.map((r) => r[stat.k].tv);
      close(stat.mean, shifts.reduce((s, x) => s + x) / count);
      assert.equal(stat.peak, shifts.indexOf(Math.max(...shifts)));
      assert.equal(stat.flips, runs.filter((r) => r[stat.k].changed).length);
    }
    for (const [i, k] of baseline.trace.pair.entries()) {
      closeVector(runs[0][k].probs, baseline.trace.probs[i], 1e-6);
      for (const [j, e] of entries.entries())
        closeVector(runs[j][k].probs, e.sweep['h' + (i + 3)].probs[0], 1e-6);
    }
    assert.throws(() => analyze(data, [...samples, samples[0]]));
  }
  assert.throws(() =>
    analyze(
      { layers: 28, heads: 16, runs: captures.map((e) => e.atlas) },
      captures.map((e) => e.sample).reverse(),
    ),
  );
});

test('game atlas and pairs accept 1024 tokens including the last key, but no more', () => {
  const [entry] = require('../deep-2.js');
  const { heads } = require('../pairs-data.js');
  const ids = Array.from({ length: 1024 }, (_, i) => i);
  const bytes = Buffer.alloc(448 * 1024 * 4);
  for (let i = 0; i < 448; i++) bytes.writeFloatLE(1, 4 * ((i + 1) * 1024 - 1));
  const prompts = [{ ...entry.sample, ids }];
  const atlas = {
    layers: 28,
    heads: 16,
    runs: [{ ...entry.atlas, ids, attention: bytes.toString('base64') }],
  };
  const pairs = { heads, runs: [{ ...entry.pairs, ids }] };
  const joint = require('../pairs-math.js').analyze;
  const { runs } = analyze(atlas, prompts);
  assert.equal(runs[0][447].attention[1023], 1);
  assert.equal(joint(pairs, prompts, runs).all.length, 66);
  ids.push(1024);
  assert.throws(() => analyze(atlas, prompts), /input dimensions/);
  assert.throws(() => joint(pairs, prompts, runs), /dimensions/);
});

test('recorded heads align with L14 sweep endpoints, sampled Q/K rows and all-head means', () => {
  const samples = require('../samples.js')[0];
  const data = require('../atlas-data.js');
  const sweep = require('../sweep-data.js');
  const { runs } = analyze(data, samples);
  for (const [i, sample] of samples.entries()) {
    const file = join(__dirname, '..', 'qkv-data', String(i).padStart(2, '0') + '.js');
    const text = readFileSync(file, 'utf8').trim();
    const qkv = JSON.parse(text.slice(text.indexOf('{'), -2));
    for (const head of [3, 4]) {
      const k = (14 - 1) * 16 + head - 1;
      const ref = sweep.runs[i]['h' + head];
      closeVector(data.runs[i].logits[k], ref.logits[0], 1e-4);
      closeVector(runs[i][k].probs, ref.probs[0], 1e-5);
    }
    for (const [l, layer] of sample.layers.entries()) {
      const start = (layer - 1) * 16;
      for (const head of [3, 4]) {
        const vectors = decode(qkv, sample, l, head);
        const last = attention(vectors).weights.slice(-vectors.n);
        closeVector(runs[i][start + head - 1].attention, last, 3e-6);
      }
      const mean = new Float64Array(sample.ids.length);
      for (const item of runs[i].slice(start, start + 16)) {
        item.attention.forEach((x, j) => (mean[j] += x / 16));
      }
      closeVector(mean, sample.attn[l], 1e-7);
    }
  }
});
