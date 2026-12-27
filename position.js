// Shared board for the two controlled-intervention views.
const GomokuPosition = (() => {
  const names = ['A', 'B', 'C'],
    colors = ['#6848bd', '#007e82', '#bd5117'];
  // The lesson uses a D4..L12 crop. Actual games may cover the full board.
  function draw({ mount, sample, rows, pick, withReply, T, full = false }) {
    const { key, bestOf } = GomokuSearch;
    const entry = rows[pick],
      optimal = bestOf(rows);
    const all = full || (typeof GomokuDeep !== 'undefined' && GomokuDeep.active);
    const start = all ? 0 : 3,
      count = 15 - 2 * start,
      size = 52 + (count - 1) * 34;
    const xy = (k) => [26 + ((k % 15) - start) * 34, 26 + (Math.floor(k / 15) - start) * 34];
    const circle = (x, y, r, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
    const label = (x, y, v, size = 11, fill = '#704c2e') =>
      `<text x="${x}" y="${y + 4}" font-size="${size}" text-anchor="middle" font-weight="600" fill="${fill}">${v}</text>`;
    let svg = `<svg viewBox="0 0 ${size} ${size}" role="img" aria-label="${T('模型落点', 'Model move')} ${entry.s}"><defs>
    <linearGradient id="wood" x2=".8" y2="1"><stop stop-color="#f9e3bb"/><stop offset="1" stop-color="#e8bb7c"/></linearGradient>
    <radialGradient id="black" cx=".34" cy=".28" r=".7"><stop stop-color="#4e5052"/><stop offset="1" stop-color="#121518"/></radialGradient>
    <radialGradient id="white" cx=".33" cy=".3" r=".72"><stop stop-color="white"/><stop offset=".8" stop-color="#f8f6f1"/><stop offset="1" stop-color="#dbd9d2"/></radialGradient></defs>
    <rect width="${size}" height="${size}" rx="11" fill="url(#wood)"/>`;
    for (let l = 0; l < count; l++) {
      const p = 26 + l * 34;
      svg +=
        `<path d="M26 ${p}H${size - 26} M${p} 26 V${size - 26}" stroke="#926739" stroke-width=".85"/>` +
        label(p, 10, 'ABCDEFGHIJKLMNO'[l + start]) +
        label(12, p, l + 1 + start);
    }
    const stars = all ? [3, 7, 11] : [0, 4, 8];
    for (const n of stars)
      for (const m of stars)
        if ((n === stars[1]) === (m === stars[1]))
          svg += circle(26 + n * 34, 26 + m * 34, 2.6, '#6d4e32');
    function stone(s, white, trial) {
      const [x, y] = xy(key(s));
      svg +=
        circle(x + 0.6, y + 1.6, 14.9, '#63401658') +
        circle(x, y, 14.6, white ? 'url(#white)' : 'url(#black)');
      if (trial) svg += label(x, y, white ? '1' : '2', 14, white ? '#302c29' : '#fff');
    }
    sample.moves.forEach((s, k) => stone(s, k % 2, false));
    if (withReply) {
      stone(entry.s, true, true);
      if (entry.reply) stone(entry.reply, false, true);
      if (entry.line) {
        const [a, b] = xy(entry.line[0]),
          [x, y] = xy(entry.line[4]);
        svg += `<path d="M${a} ${b}L${x} ${y}" stroke="#e15426" stroke-width="4" stroke-linecap="round" opacity=".78"/>`;
      }
    } else
      sample.opts.forEach((s, c) => {
        const [x, y] = xy(key(s));
        if (s === optimal.s)
          svg += `<rect x="${x - 15.6}" y="${y - 15.6}" width="31.2" height="31.2" rx="3" stroke="#1a3934" stroke-width="2.2" fill="none"/>`;
        svg +=
          circle(x, y, 13, colors[c]) +
          circle(x, y, 11.4, pick === c ? colors[c] : '#fffaf2') +
          label(x, y, names[c], 13, pick === c ? 'white' : colors[c]);
      });
    mount.innerHTML = svg + '</svg>';
  }
  return { draw, names, colors };
})();
