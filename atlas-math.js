// One intervention per head and prompt. Attention rows come from the unmodified run.
const GomokuAtlasMath = (() => {
  const layers = 28,
    heads = 16,
    size = layers * heads;
  const shape = (x, n) => Array.isArray(x) && x.length === n;
  const best = (p) => p.indexOf(Math.max(...p));

  function checkInput(run, sample) {
    const n = sample?.ids?.length;
    if (
      !Number.isInteger(n) ||
      n < 1 ||
      n > 1024 ||
      !shape(sample.ids, n) ||
      !shape(run?.ids, n) ||
      !shape(run.opts, 3) ||
      !shape(sample.opts, 3) ||
      !shape(run.logits, size) ||
      !shape(sample.probs, 3)
    )
      throw Error('Invalid atlas input dimensions');
    for (let j = 0; j < n; j++) {
      const id = run.ids[j];
      if (!Number.isSafeInteger(id) || id < 0 || id !== sample.ids[j])
        throw Error('Prompt token mismatch');
    }
    if (new Set(run.opts).size !== 3) throw Error('Duplicate candidates');
    for (let j = 0; j < 3; j++) {
      const move = run.opts[j];
      if (typeof move !== 'string' || !move || move !== sample.opts[j])
        throw Error('Candidate order mismatch');
    }
    checkDistribution(sample.probs);
  }

  function checkDistribution(p) {
    let sum = 0;
    for (const x of p) {
      if (!Number.isFinite(x) || x < 0 || x > 1) throw Error('Invalid probability');
      sum += x;
    }
    if (Math.abs(sum - 1) > 1e-6) throw Error('Probabilities must sum to one');
  }

  function attentionRows(encoded, n) {
    const count = size * n;
    if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil((count * 4) / 3))
      throw Error('Unexpected attention data length');
    const raw = atob(encoded);
    if (raw.length !== count * 4) throw Error('Incomplete attention data');
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) values[i] = view.getFloat32(i * 4, true);
    return values;
  }

  function softmax(logits) {
    if (!shape(logits, 3)) throw Error('Expected three scores');
    const max = Math.max(...logits);
    const weights = Array.from(logits, (x) => {
      if (!Number.isFinite(x)) throw Error('Invalid candidate score');
      return Math.exp(x - max);
    });
    const sum = weights[0] + weights[1] + weights[2];
    return weights.map((x) => x / sum);
  }

  function analyze(data, samples) {
    // A game turn contains one or two measured orders. The reference atlas has eight inputs.
    const inputs = samples?.length;
    if (
      ![1, 2, 8].includes(inputs) ||
      data?.layers !== layers ||
      data.heads !== heads ||
      !shape(data.runs, inputs) ||
      !shape(samples, inputs)
    )
      throw Error(
        'Expected one or two game prompts or eight reference prompts, each with 28 layers and 16 heads',
      );
    const summary = Array.from({ length: size }, (_, k) => ({
      layer: Math.floor(k / heads) + 1,
      head: (k % heads) + 1,
      k,
      flips: 0,
      mean: 0,
      max: 0,
      peak: 0,
    }));
    const runs = Array.from(data.runs, (run, i) => {
      const sample = samples[i];
      checkInput(run, sample);
      const base = best(sample.probs);
      const n = sample.ids.length;
      const rows = attentionRows(run.attention, n);
      return summary.map((stats) => {
        const { layer, head, k } = stats;
        const attention = rows.subarray(k * n, (k + 1) * n);
        checkDistribution(attention);
        const probs = softmax(run.logits[k]);
        const pick = best(probs);
        const changed = pick !== base;
        // Total variation distance, capped for float32 rounding in baseline probabilities.
        const tv = Math.min(1, probs.reduce((s, x, j) => s + Math.abs(x - sample.probs[j]), 0) / 2);
        if (changed) stats.flips++;
        stats.mean += tv / inputs;
        if (tv > stats.max) {
          stats.max = tv;
          stats.peak = i;
        }
        return { layer, head, k, probs, pick, base, changed, tv, attention };
      });
    });
    return { runs, summary };
  }
  return { analyze };
})();
if (typeof module !== 'undefined') module.exports = GomokuAtlasMath;
