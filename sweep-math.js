// A point is a recorded forward pass with one L14 head scaled before o_proj.
const GomokuSweepMath = (() => {
  function vector(values, size) {
    if (!Array.isArray(values) || values.length !== size) return false;
    for (const value of values) if (!Number.isFinite(value)) return false;
    return true;
  }

  function matches(run, sample) {
    const { ids, opts } = run;
    return (
      Array.isArray(sample?.ids) &&
      sample.ids.length > 0 &&
      vector(ids, sample.ids.length) &&
      ids.every((v, i) => Number.isSafeInteger(v) && v >= 0 && v === sample.ids[i]) &&
      Array.isArray(sample.opts) &&
      sample.opts.length === 3 &&
      Array.isArray(opts) &&
      opts.length === 3 &&
      new Set(opts).size === 3 &&
      Array.from(opts).every((v, i) => typeof v === 'string' && v.length && v === sample.opts[i])
    );
  }

  function point(scale, logits, probs) {
    if (!vector(logits, 3) || !vector(probs, 3)) throw Error('Invalid readout shape');
    const max = Math.max(...logits);
    const mass = logits.map((x) => Math.exp(x - max));
    const sum = mass[0] + mass[1] + mass[2];
    // Captures use float32. Keep the recorded probabilities, checking in float64.
    if (
      Math.abs(probs[0] + probs[1] + probs[2] - 1) > 1e-6 ||
      probs.some((p, k) => p < 0 || p > 1 || Math.abs(p - mass[k] / sum) > 1e-6)
    )
      throw Error('Invalid probabilities or inconsistent logits');
    return {
      scale,
      probs: probs.slice(),
      logits: logits.slice(),
      pick: probs.indexOf(Math.max(...probs)),
    };
  }

  function series(data, sample, index, head) {
    if (!Number.isInteger(index) || index < 0 || index >= 8 || ![3, 4].includes(head))
      throw RangeError('Unknown sweep input or head');
    if (
      data?.layer !== 14 ||
      !vector(data.scale, 21) ||
      data.scale.some((v, i) => v !== 5 * i) ||
      !Array.isArray(data.runs) ||
      data.runs.length !== 8
    )
      throw Error('Invalid sweep layout');
    return build(data.runs[index], sample, head, data.scale);
  }

  // A deep link represents one move, with its own prompt and candidate order.
  // Never index into the eight unrelated preset inputs on this path.
  function forMove({ sample, sweep }, head) {
    if (![3, 4].includes(head)) throw RangeError('Unknown sweep head');
    const scales = Array.from({ length: 21 }, (_, k) => k * 5);
    const result = build(sweep, sample, head, scales);
    const full = result.points[20];
    if (
      !vector(sample.logits, 3) ||
      !vector(sample.probs, 3) ||
      full.logits.some((x, i) => Math.abs(x - sample.logits[i]) > 1e-4 + 1e-5 * Math.abs(x)) ||
      full.probs.some((x, i) => Math.abs(x - sample.probs[i]) > 1e-5)
    )
      throw Error('Full-strength sweep differs from the recorded move');
    return result;
  }

  function build(run, sample, head, scales) {
    if (!run || !matches(run, sample)) throw Error('Prompt or candidate order mismatch');
    const record = run['h' + head];
    if (
      !vector(record?.output, 128) ||
      !Array.isArray(record.logits) ||
      !Array.isArray(record.probs) ||
      record.logits.length !== scales.length ||
      record.probs.length !== scales.length
    )
      throw Error('Invalid head record');

    const output = record.output.slice();
    let peak = 0;
    for (let k = 1; k < output.length; k++)
      if (Math.abs(output[k]) > Math.abs(output[peak])) peak = k;
    const points = scales.map((scale, i) => point(scale, record.logits[i], record.probs[i]));
    // In order of decreasing retention, each index names the lower endpoint of a sampled interval.
    const flips = [];
    for (let t = points.length - 2; t >= 0; t--)
      if (points[t].pick !== points[t + 1].pick) flips.push(t);
    return { points, flips, output, peak };
  }
  return { series, forMove };
})();
if (typeof module !== 'undefined') module.exports = GomokuSweepMath;
