// Shared, deterministic experiment helpers. No model scores are simulated here.
const GomokuLab = ((engine) => {
  const { key, name, WIN, lines, evaluate, transform } = engine;
  const letters = 'ABCDEFGHIJKLMNO';
  const parse = (text) =>
    text
      .trim()
      .toUpperCase()
      .split(/[\s,，;；→]+/u)
      .filter(Boolean);
  function boardFor(moves, opts = []) {
    if (moves.length < 1 || moves.length > 221 || moves.length % 2 !== 1) throw Error('turn');
    if (opts.length && opts.length !== 3) throw Error('candidates');
    const all = [...moves, ...opts];
    if (!all.every((s) => /^[A-O](?:[1-9]|1[0-5])$/.test(s))) throw Error('coordinates');
    if (new Set(all).size !== all.length) throw Error('duplicate');
    const b = new Int8Array(225);
    moves.forEach((id, i) => (b[key(id)] = i % 2 ? 1 : -1));
    if (Math.abs(evaluate(b).v) === WIN) throw Error('finished');
    return b;
  }
  // Heuristic shortlist for the *optional* local probe. Both sides see exactly the same options.
  function shortlist(moves) {
    const b = boardFor(moves);
    const candidates = [];
    for (let i = 0; i < b.length; i++) {
      if (b[i]) continue;
      b[i] = 1;
      const attack = evaluate(b).v;
      b[i] = -1;
      const defense = evaluate(b).v;
      b[i] = 0;
      const priority = attack === WIN ? 3 : defense === -WIN ? 2 : 1;
      const distance = ((i % 15) - 7) ** 2 + (Math.floor(i / 15) - 7) ** 2;
      candidates.push({ id: name(i), priority, value: attack - defense, distance });
    }
    return candidates
      .sort((a, b) => b.priority - a.priority || b.value - a.value || a.distance - b.distance)
      .slice(0, 3)
      .map((c) => c.id);
  }
  const best = (t) => t.probs.indexOf(Math.max(...t.probs));
  function summary(groups) {
    return groups.slice(0, 4).map((group, v) => {
      let hits = 0,
        flips = 0;
      const cells = group.map((t, k) => {
        // Match by option index across board transforms, but by physical coordinates across order flips.
        const pos = groups[0][k].opts[best(t)],
          p = t.opts[best(t)],
          other = group[k ^ 1];
        const changed = p !== other.opts[best(other)];
        if (k % 2 === 0 && changed) flips++;
        const correct = k >= 6 ? null : pos === ['J8', 'K7', 'H8'][Math.floor(k / 2)];
        if (correct) hits++;
        return { v, k, p, pos, correct, changed };
      });
      return { cells, hits, flips };
    });
  }
  function frames(rows, modelIndex, algoIndex) {
    const list = [{ i: -1, reply: false }];
    for (const i of new Set([modelIndex, algoIndex])) {
      list.push({ i, reply: false });
      if (rows[i].reply) list.push({ i, reply: true });
    }
    return list;
  }
  return { parse, boardFor, shortlist, summary, frames };
})(typeof module !== 'undefined' ? require('./search.js') : GomokuSearch);
if (typeof module !== 'undefined') module.exports = GomokuLab;
