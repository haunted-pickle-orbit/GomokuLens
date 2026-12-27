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
  return { decode, attention, read };
})();
if (typeof module !== 'undefined') module.exports = QKVMath;
