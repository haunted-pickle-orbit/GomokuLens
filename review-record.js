// A review keeps the complete game, even if the slider is on an earlier move.
// Only model measurements are loaded from disk. Browser search is reproducible from its settings.
function GomokuRecord({ parseRecord, coords, search, readProbe, lab, math }) {
  const format = 'gomokulens-review-v1';
  function check(probe, moves, pair) {
    const opts = lab.shortlist(moves);
    const model = readProbe(probe, moves, opts, probe.modelType);
    const trace = math.decode(probe, moves, opts);
    if (pair && pair.some((k, i) => k !== trace.pair[i])) throw Error('head mismatch');
    return { model, trace };
  }
  function pack(history, reports, cursor) {
    return {
      format,
      moves: history.map(coords),
      cursor,
      turns: Array.from({ length: Math.floor(history.length / 2) }, (_, n) => {
        const rep = reports[2 * n + 1];
        return {
          depth: rep?.depth ?? 3,
          prune: rep?.prune ?? true,
          probe: rep?.probe ?? null,
          playedBy: rep?.playedBy || 'record',
        };
      }),
    };
  }
  function unpack(obj, sample = false) {
    if (
      !Array.isArray(obj?.moves) ||
      !obj.moves.length ||
      obj.moves.length > 225 ||
      obj.moves.some((x) => typeof x !== 'string' || !/^[A-O]([1-9]|1[0-5])$/.test(x))
    )
      throw Error('coordinates');
    const history = parseRecord(obj.moves.join(','));
    const turns = sample
      ? obj.probes.map((probe) => ({ probe, depth: 3, prune: true, playedBy: 'model' }))
      : obj.turns;
    const cursor = sample ? 2 : obj.cursor;
    if (
      (!sample && obj.format !== format) ||
      !Array.isArray(turns) ||
      turns.length !== Math.floor(history.length / 2) ||
      !Number.isInteger(cursor) ||
      cursor < 0 ||
      cursor > history.length
    )
      throw Error('format');
    const reports = [];
    for (const [i, row] of turns.entries()) {
      const base = i * 2 + 1;
      const { probe, depth, prune, playedBy } = row;
      if (
        ![2, 3, 4].includes(depth) ||
        typeof prune !== 'boolean' ||
        !['model', 'search', 'record'].includes(playedBy)
      )
        throw Error('settings');
      // Reconstruct depth four lazily for long imported games.
      const report = depth === 4 ? { depth, prune } : search(history.slice(0, base), depth, prune);
      if (probe) {
        const { model } = check(probe, obj.moves.slice(0, base));
        if (playedBy === 'model' && model.i !== history[base]) throw Error('move mismatch');
        report.probe = probe;
        report.model = model;
      }
      report.playedBy = playedBy;
      reports[base] = report;
    }
    return { history, reports, cursor };
  }
  return { check, pack, unpack };
}
if (typeof module !== 'undefined') module.exports = GomokuRecord;
