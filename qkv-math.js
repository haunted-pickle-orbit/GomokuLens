// One Qwen3 query head; Q and K already include normalization and rotary positions.
const QKVMath = (() => {
  function unpack(encoded, count) {
    if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil((4 * count) / 3))
      throw Error('Unexpected vector size');
    const binary = atob(encoded);
    if (binary.length !== count * 4) throw Error('Incomplete vector');
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
    const raw = new DataView(bytes.buffer);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = raw.getFloat32(i * 4, true);
      if (!Number.isFinite(out[i])) throw Error('Non-finite vector');
    }
    return out;
  }
  function decode(record, example, layer, head) {
    const { ids, width, kvHead } = record;
    if (
      !Array.isArray(ids) ||
      ids.length < 1 ||
      ids.length > 512 ||
      ids.length !== example.ids.length ||
      ids.some((x, i) => x !== example.ids[i]) ||
      record.layers[layer] !== example.layers[layer] ||
      !Number.isInteger(width) ||
      width < 1 ||
      width > 1024 ||
      !Number.isInteger(kvHead) ||
      kvHead < 1 ||
      kvHead > 2 ||
      ![3, 4].includes(head) ||
      !record.heads.includes(head)
    )
      throw Error('Probe metadata mismatch');
    const data = record.data[layer],
      count = width * ids.length;
    return {
      n: ids.length,
      width,
      kvHead,
      q: unpack(data['q' + head], count),
      k: unpack(data.k, count),
      v: unpack(data.v, count),
    };
  }
  function dot(Q, K, i, j, w) {
    let sum = 0;
    for (let t = 0; t < w; t++) sum += Q[i * w + t] * K[j * w + t];
    return sum;
  }
  // Each row is normalized over keys 0..i. Future keys keep a weight of zero.
  function attention({ q, k, width: w, n }) {
    const scores = new Float64Array(n * n).fill(-Infinity);
    const weights = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      const start = i * n;
      let max = -Infinity;
      for (let j = 0; j <= i; j++) {
        const x = dot(q, k, i, j, w) / Math.sqrt(w);
        scores[start + j] = x;
        max = Math.max(max, x);
      }
      let sum = 0;
      for (let j = 0; j <= i; j++) sum += weights[start + j] = Math.exp(scores[start + j] - max);
      for (let j = 0; j <= i; j++) weights[start + j] /= sum;
    }
    return { scores, weights };
  }
  function read(vectors, attention, i, j, ablated = false) {
    const { q, k, v, width: w, n } = vectors;
    if (![i, j].every((x) => Number.isInteger(x) && x >= 0 && x < n))
      throw RangeError('Token out of range');
    const weights = attention.weights.subarray(i * n, (i + 1) * n);
    const output = new Float64Array(w);
    const products = new Float64Array(w),
      contribution = new Float64Array(w);
    for (let a = 0; a <= i; a++) for (let t = 0; t < w; t++) output[t] += weights[a] * v[a * w + t];
    for (let t = 0; t < w; t++) {
      products[t] = q[i * w + t] * k[j * w + t];
      contribution[t] = weights[j] * v[j * w + t];
    }
    return {
      dot: dot(q, k, i, j, w),
      score: attention.scores[i * n + j],
      scores: attention.scores.subarray(i * n, (i + 1) * n),
      row: i,
      width: w,
      values: v,
      masked: j > i,
      weight: weights[j],
      weights,
      output,
      sent: ablated ? new Float64Array(w) : output,
      products,
      contribution,
      query: q.subarray(i * w, (i + 1) * w),
      key: k.subarray(j * w, (j + 1) * w),
      value: v.subarray(j * w, (j + 1) * w),
    };
  }
  function largestGap(a, b) {
    let index = 0;
    for (let k = 1; k < a.length; k++)
      if (Math.abs(a[k] - b[k]) > Math.abs(a[index] - b[index])) index = k;
    return index;
  }

  // Removing a key changes the normalizer for every other key in this query.
  // Recompute from logits so this also works when the removed weight rounds to 1.
  function excludeKey(head, j, dim) {
    const { scores, row, width, values } = head;
    if (j > row) return head.output[dim];
    if (row === 0) return null;
    let max = -Infinity;
    for (let k = 0; k <= row; k++) if (k !== j) max = Math.max(max, scores[k]);
    let sum = 0,
      weighted = 0;
    for (let k = 0; k <= row; k++) {
      if (k === j) continue;
      const mass = Math.exp(scores[k] - max);
      sum += mass;
      weighted += mass * values[k * width + dim];
    }
    return weighted / sum;
  }

  function compare({ a, b, j, dim }) {
    const n = a.weights.length;
    if (a.row !== b.row || n !== b.weights.length || a.width !== b.width)
      throw Error('Both heads must describe the same query row and shape');
    if (!Number.isInteger(j) || j < 0 || j >= n) throw RangeError('Token out of range');
    if (!Number.isInteger(dim) || dim < 0 || dim >= a.width)
      throw RangeError('Dimension out of range');

    const rows = Array.from({ length: n }, (_, k) => {
      const index = k * a.width + dim;
      const value = a.values[index];
      if (value !== b.values[index]) throw Error('Heads must share the same values');
      const w3 = a.weights[k],
        w4 = b.weights[k];
      const masked = k > a.row;
      return { k, value, w3, w4, c3: masked ? 0 : w3 * value, c4: masked ? 0 : w4 * value, masked };
    });
    function summarize(head, field) {
      let positive = 0,
        negative = 0;
      for (const row of rows) {
        const term = row[field];
        if (term > 0) positive += term;
        else negative += term;
      }
      const output = head.output[dim];
      const without = excludeKey(head, j, dim);
      return {
        positive,
        negative,
        output,
        sent: head.sent[dim],
        without,
        delta: without === null ? null : without - output,
      };
    }
    return {
      rows,
      peak: largestGap(a.output, b.output),
      biggest: largestGap(a.weights, b.weights),
      h3: summarize(a, 'c3'),
      h4: summarize(b, 'c4'),
    };
  }
  return { decode, attention, read, compare };
})();
if (typeof module !== 'undefined') module.exports = QKVMath;
