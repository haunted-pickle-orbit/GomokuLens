// Two-ply reference search for the comparison lab. White is +1; black is -1.
const GomokuSearch = (() => {
  const letters = 'ABCDEFGHIJKLMNO',
    abc = 'ABC';
  const name = (k) => letters[k % 15] + (Math.floor(k / 15) + 1),
    key = (t) => letters.indexOf(t[0]) + 15 * (Number(t.slice(1)) - 1);
  const order = Array.from({ length: 225 }, (_, i) => Math.floor(i / 15) + 15 * (i % 15)),
    WIN = 1000000;
  const lines = [];
  for (let y = 0; y < 15; y++)
    for (let x = 0; x < 15; x++)
      for (const [dx, dy] of [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
      ]) {
        if (x + 4 * dx >= 15 || y + 4 * dy >= 15 || y + 4 * dy < 0) continue;
        lines.push(Array.from({ length: 5 }, (_, k) => x + k * dx + 15 * (y + k * dy)));
      }
  function evaluate(b) {
    let total = 0;
    for (const line of lines) {
      let w = 0,
        k = 0;
      for (const i of line) {
        if (b[i] === 1) w++;
        if (b[i] === -1) k++;
      }
      if (w === 5 || k === 5) return { v: w === 5 ? WIN : -WIN, line };
      if (!k && w) total += 6 ** (w - 1);
      if (!w && k) total -= 6 ** (k - 1);
    }
    return { v: total };
  }
  function search(data) {
    const b = new Int8Array(225);
    data.moves.forEach((s, i) => (b[key(s)] = i % 2 ? 1 : -1));
    return data.opts.map((s) => {
      const z = key(s);
      b[z] = 1;
      const now = evaluate(b);
      let worst = { v: Infinity },
        n = 0,
        reply = null;
      if (now.v === WIN) worst = now;
      else
        for (const k of order) {
          if (b[k]) continue;
          b[k] = -1;
          n++;
          const e = evaluate(b);
          if (e.v < worst.v) {
            worst = e;
            reply = name(k);
          }
          b[k] = 0;
        }
      b[z] = 0;
      return { s, n, now: now.v, reply, ...worst };
    });
  }
  const bestOf = (R) =>
    R.reduce((a, b) =>
      a.v > b.v || (a.v === b.v && order.indexOf(key(a.s)) < order.indexOf(key(b.s))) ? a : b,
    );

  function transform(pos, turns, flip) {
    let x = key(pos) % 15,
      y = Math.floor(key(pos) / 15);
    for (let k = 0; k < turns; k++) [x, y] = [14 - y, x];
    return name(y * 15 + (flip ? 14 - x : x));
  }
  return { key, name, WIN, lines, evaluate, search, bestOf, transform };
})();
if (typeof module !== 'undefined') module.exports = GomokuSearch;
