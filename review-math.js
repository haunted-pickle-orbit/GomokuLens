// Final-query slices only: no n × n attention matrix is needed for a move.
const GomokuReviewMath = ((lab) => {
  const shape = (a, n) => Array.isArray(a) && a.length === n;
  const integer = (x, max) => Number.isSafeInteger(x) && x >= 0 && x < max;
  function checkVector(row, width) {
    if (!shape(row, width)) throw Error('Invalid probe vector length');
    for (const x of row) if (!Number.isFinite(x)) throw Error('Invalid probe vector');
  }

  function unpack(encoded, count) {
    if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil((count * 4) / 3))
      throw Error('Unexpected trace size');
    const binary = atob(encoded);
    if (binary.length !== count * 4) throw Error('Incomplete trace');
    const out = new Float32Array(count);
    const bytes = new Uint8Array(out.buffer);
    for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
    // Decode in place, including on a big-endian host.
    const view = new DataView(out.buffer);
    for (let i = 0; i < count; i++) {
      out[i] = view.getFloat32(i * 4, true);
      if (!Number.isFinite(out[i])) throw Error('Non-finite trace value');
    }
    return out;
  }

  function distribution(p, n) {
    if (!shape(p, n) && !(p instanceof Float32Array && p.length === n))
      throw Error('Unexpected probability count');
    let total = 0;
    for (const x of p) {
      if (!Number.isFinite(x) || x < 0 || x > 1) throw Error('Invalid probability');
      total += x;
    }
    if (Math.abs(total - 1) > 1e-5) throw Error('Probabilities must sum to one');
  }

  function checkSoftmax(scores, weights, tolerance) {
    const max = Math.max(...scores);
    const mass = scores.map((x) => Math.exp(x - max));
    const z = mass.reduce((a, b) => a + b, 0);
    for (let j = 0; j < scores.length; j++)
      if (Math.abs(weights[j] - mass[j] / z) > tolerance) throw Error('Inconsistent softmax');
  }

  function checkProbe(data, moves, opts) {
    if (
      !Array.isArray(moves) ||
      moves.length > 221 ||
      !shape(opts, 3) ||
      !shape(data?.moves, moves.length) ||
      !shape(data.opts, 3)
    )
      throw Error('Invalid board');
    lab.boardFor(moves, opts);
    for (const [actual, expected] of [
      [data.moves, moves],
      [data.opts, opts],
    ])
      for (let j = 0; j < expected.length; j++)
        if (typeof actual[j] !== 'string' || actual[j] !== expected[j])
          throw Error('Board or candidate order mismatch');
    // Keep the prompt check in sync with experiments/infer.py build_prompt.
    const prompt =
      '五子棋，黑先白后，双方交替落子，先连成五子者胜。棋谱：' +
      moves.join(' ') +
      '。现在轮到白棋。请选择最佳落点，只回答一个字母。A=' +
      opts[0] +
      ' B=' +
      opts[1] +
      ' C=' +
      opts[2] +
      '。答案：';
    const n = data.ids?.length;
    if (
      !shape(data.ids, n) ||
      n < 1 ||
      n > 1024 ||
      !shape(data.tokens, n) ||
      data.prompt !== prompt ||
      !shape(data.answerIds, 3) ||
      new Set(data.answerIds).size !== 3 ||
      !shape(data.attn, 3) ||
      !shape(data.vectors, 4) ||
      !Number.isSafeInteger(data.dim) ||
      data.dim < 24 ||
      !['causal', 'embedding'].includes(data.modelType)
    )
      throw Error('Invalid probe metadata');
    for (const id of [...data.ids, ...data.answerIds])
      if (!Number.isSafeInteger(id) || id < 0) throw Error('Invalid token ID');
    let offset = 0;
    for (const part of data.tokens) {
      if (typeof part !== 'string' || !prompt.startsWith(part, offset))
        throw Error('Token mismatch');
      offset += part.length;
    }
    if (offset !== prompt.length) throw Error('Incomplete prompt');
    checkVector(data.logits, 3);
    for (const row of data.vectors) checkVector(row, 24);
    distribution(data.probs, 3);
    checkSoftmax(data.logits, data.probs, 1e-6);
    return n;
  }

  function dot(q, k, j) {
    let sum = 0;
    for (let t = 0; t < q.length; t++) sum += q[t] * k[j * q.length + t];
    return sum;
  }

  function decode(data, moves, opts) {
    const n = checkProbe(data, moves, opts);
    const { layers, heads, width, pair, probs, rows: raw } = data.trace ?? {};
    if (
      data.traceSkipped != null ||
      !integer(layers, 4097) ||
      layers < 3 ||
      !integer(heads, 4097) ||
      heads < 1 ||
      layers * heads > 4096 ||
      heads !== data.heads ||
      !shape(data.layers, 3) ||
      data.layers[0] !== 1 ||
      data.layers[1] !== Math.ceil(layers / 2) ||
      data.layers[2] !== layers ||
      !integer(width, 1025) ||
      width < 1 ||
      !shape(pair, 2) ||
      pair[0] === pair[1] ||
      !integer(pair[0], layers * heads) ||
      !integer(pair[1], layers * heads) ||
      !shape(raw, 2) ||
      !shape(probs, 3)
    )
      throw Error('Invalid trace metadata');
    for (const p of probs) distribution(p, 3);
    const attention = unpack(data.trace.attention, layers * heads * n);
    for (let i = 0; i < attention.length; i += n) distribution(attention.subarray(i, i + n), n);
    for (const [i, layer] of data.layers.entries()) {
      const mean = data.attn[i];
      distribution(mean, n);
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let h = 0; h < heads; h++) sum += attention[((layer - 1) * heads + h) * n + j];
        if (Math.abs(sum / heads - mean[j]) > 1e-6) throw Error('Layer attention mismatch');
      }
    }

    const rows = [];
    for (const [i, row] of raw.entries()) {
      const q = unpack(row?.q, width);
      // GQA may share the same K and V matrices between the two query heads.
      const k = i && row.k === raw[0].k ? rows[0].k : unpack(row.k, n * width);
      const v = i && row.v === raw[0].v ? rows[0].v : unpack(row.v, n * width);
      const start = pair[i] * n;
      const scores = new Float64Array(n);
      for (let j = 0; j < n; j++) scores[j] = dot(q, k, j) / Math.sqrt(width);
      checkSoftmax(scores, attention.subarray(start, start + n), 1e-5);
      rows.push({ q, k, v });
    }
    return {
      attention,
      layers,
      heads,
      pair: pair.slice(),
      probs: probs.map((p) => p.slice()),
      width,
      rows,
      n,
    };
  }

  function read(trace, which, j) {
    const { n, width, rows, pair, attention } = trace;
    if (!integer(which, 2) || !integer(j, n)) throw RangeError('Head or token out of range');
    const row = rows[which];
    const q = row.q,
      k = row.k.subarray(j * width, (j + 1) * width),
      v = row.v.subarray(j * width, (j + 1) * width);
    const start = pair[which] * n;
    const weights = attention.subarray(start, start + n);
    const weight = weights[j],
      products = new Float64Array(width),
      contribution = new Float64Array(width),
      output = new Float64Array(width);
    let sum = 0;
    for (let t = 0; t < width; t++) {
      sum += products[t] = q[t] * k[t];
      contribution[t] = weight * v[t];
    }
    for (let a = 0; a < n; a++)
      for (let t = 0; t < width; t++) output[t] += weights[a] * row.v[a * width + t];
    return {
      q,
      k,
      v,
      products,
      contribution,
      output,
      weight,
      score: sum / Math.sqrt(width),
      dot: sum,
      weights,
    };
  }

  return { decode, read };
})(typeof module !== 'undefined' ? require('./lab.js') : GomokuLab);
if (typeof module !== 'undefined') module.exports = GomokuReviewMath;
