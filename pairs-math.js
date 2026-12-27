// Each row is a new measurement, with both heads off on the same prompt.
const GomokuPairsMath = (() => {
  const atlasSize = 28 * 16,
    subsetSize = 12;
  const shape = (x, n) => Array.isArray(x) && x.length === n;
  const validHead = (k) => Number.isInteger(k) && k >= 0 && k < atlasSize;
  const best = (p) => p.indexOf(Math.max(...p));
  const distance = (p, q) => Math.min(1, p.reduce((s, x, j) => s + Math.abs(x - q[j]), 0) / 2);

  function distribution(p) {
    if (!shape(p, 3)) return false;
    let total = 0;
    for (const x of p) {
      if (!Number.isFinite(x) || x < 0 || x > 1) return false;
      total += x;
    }
    return Math.abs(total - 1) <= 1e-6;
  }

  function checkRow(run, sample, singles, heads) {
    const n = sample?.ids?.length;
    if (
      !shape(sample?.ids, n) ||
      n < 1 ||
      n > 1024 ||
      !shape(run?.ids, n) ||
      !shape(run.opts, 3) ||
      !shape(sample.opts, 3) ||
      new Set(run.opts).size !== 3 ||
      !distribution(sample.probs) ||
      !shape(singles, atlasSize) ||
      !shape(run.logits, (heads.length * (heads.length - 1)) / 2)
    )
      throw Error('Invalid pair capture dimensions or baseline');
    for (let i = 0; i < n; i++) {
      const token = run.ids[i];
      if (!Number.isSafeInteger(token) || token < 0 || token !== sample.ids[i])
        throw Error('Pair prompt mismatch');
    }
    for (let j = 0; j < 3; j++) {
      const move = run.opts[j];
      if (typeof move !== 'string' || !move || move !== sample.opts[j])
        throw Error('Pair candidate mismatch');
    }
    const base = best(sample.probs);
    for (const k of heads) {
      const s = singles[k];
      if (
        s?.k !== k ||
        s.layer !== Math.floor(k / 16) + 1 ||
        s.head !== (k % 16) + 1 ||
        !distribution(s.probs) ||
        s.base !== base ||
        s.pick !== best(s.probs) ||
        s.changed !== (s.pick !== base) ||
        !Number.isFinite(s.tv) ||
        Math.abs(s.tv - distance(s.probs, sample.probs)) > 1e-6
      )
        throw Error('Mismatched single-head reference');
    }
    return base;
  }

  function softmax(scores) {
    if (!shape(scores, 3) || !Array.from(scores).every(Number.isFinite))
      throw Error('Expected three finite pair scores');
    const max = Math.max(...scores);
    const mass = scores.map((x) => Math.exp(x - max));
    const sum = mass[0] + mass[1] + mass[2];
    return mass.map((x) => x / sum);
  }

  function analyze(data, samples, runs) {
    const inputs = samples?.length;
    if (
      ![1, 2, 8].includes(inputs) ||
      !shape(data?.heads, subsetSize) ||
      !shape(data.runs, inputs) ||
      !shape(samples, inputs) ||
      !shape(runs, inputs)
    )
      throw Error('Invalid pair dataset');
    const { heads } = data;
    for (const [i, h] of heads.entries()) {
      if (!validHead(h) || (i > 0 && h <= heads[i - 1]))
        throw Error('Head IDs must be distinct and increasing');
    }
    const all = [];
    const lookup = Array.from(data.runs, (run, index) => {
      const sample = samples[index],
        singles = runs[index];
      const base = checkRow(run, sample, singles, heads);
      const recorded = new Map();
      let t = 0;
      // Match the capture order: row-major strict upper triangle of the selected heads.
      for (let i = 0; i < heads.length - 1; i++) {
        for (let j = i + 1; j < heads.length; j++) {
          const a = heads[i],
            b = heads[j];
          const probs = softmax(run.logits[t++]);
          const pick = best(probs),
            changed = pick !== base;
          const either = singles[a].changed || singles[b].changed;
          const kind = changed ? (either ? 'other' : 'joint') : either ? 'restore' : 'stable';
          const record = { probs, pick, tv: distance(probs, sample.probs), changed, kind };
          recorded.set(a * atlasSize + b, record);
          all.push({ index, a, b, ...record });
        }
      }
      return recorded;
    });
    function get(index, a, b) {
      if (
        !Number.isInteger(index) ||
        index < 0 ||
        index >= inputs ||
        !validHead(a) ||
        !validHead(b) ||
        a === b
      )
        return null;
      return lookup[index].get(Math.min(a, b) * atlasSize + Math.max(a, b)) ?? null;
    }
    return { get, all };
  }
  return { analyze };
})();
if (typeof module !== 'undefined') module.exports = GomokuPairsMath;
