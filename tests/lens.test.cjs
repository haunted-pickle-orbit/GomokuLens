const { test } = require('node:test');
const assert = require('node:assert/strict');
const data = require('../samples.js');
const { transform, search, bestOf, lines, WIN } = require('../search.js');
const pick = (r) => r.opts[r.probs.indexOf(Math.max(...r.probs))];
test('all 32 probes have aligned tokens, normalized attention and reproducible letter scores', () => {
  assert.equal(data.flat().length, 32);
  for (const r of data.flat()) {
    assert.equal(r.tokens.join(''), r.prompt);
    assert.equal(r.tokens.length, r.ids.length);
    assert.deepEqual(r.layers, [1, 14, 28]);
    assert.equal(r.attn.length, 3);
    for (const row of r.attn) {
      assert.equal(row.length, r.ids.length);
      assert.ok(row.every((x) => x >= 0 && x <= 1));
      assert.ok(Math.abs(row.reduce((a, b) => a + b) - 1) < 1e-5);
    }
    const e = r.logits.map((x) => Math.exp(x - Math.max(...r.logits)));
    const sum = e.reduce((a, b) => a + b);
    r.probs.forEach((v, i) => assert.ok(Math.abs(v - e[i] / sum) < 1e-6));
  }
});
test('the same physical move wins or blocks in each transformed tactical position', () => {
  assert.equal(lines.length, 572);
  data.forEach((group, v) =>
    group.forEach((r, i) => {
      const change = (p) => transform(p, Number(v === 1), v === 2);
      assert.deepEqual(r.moves, data[0][i].moves.map(change));
      assert.deepEqual(r.opts, data[0][i].opts.map(change));
      assert.equal(new Set([...r.moves, ...r.opts]).size, r.moves.length + 3);
      const candidates = search(r);
      const best = bestOf(candidates);
      if (i < 6) assert.equal(best.s, change(['J8', 'K7', 'H8'][Math.floor(i / 2)]));
      if (i === 2 || i === 3) {
        assert.equal(best.v, WIN);
        assert.equal(best.reply, null);
      } else if (i < 6)
        assert.ok(
          candidates.filter((a) => a !== best).every((a) => a.v === -WIN && a.reply === best.s),
        );
      else assert.equal(new Set(candidates.map((a) => a.v)).size, 1);
      assert.equal(best.s, bestOf(search(group[i ^ 1])).s);
    }),
  );
});
test('documented changes after reordering and head ablation', () => {
  assert.deepEqual(data[0].slice(0, 2).map(pick), ['J8', 'F7']);
  assert.equal(data[0].filter((r, i) => pick(r) !== pick(data[3][i])).length, 2);
  for (const [i, r] of data[0].entries())
    assert.deepEqual(r.attn.slice(0, 2), data[3][i].attn.slice(0, 2));
});
