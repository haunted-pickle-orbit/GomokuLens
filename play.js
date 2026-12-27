'use strict';

// Freestyle 15×15. Positive scores favor White. Evaluate the 572 five-cell
// windows incrementally, updating only the ones containing the stone played.
const SIZE = 15, COUNT = SIZE * SIZE, WIN = 1_000_000, WIDTH = 12;
const coords = i => 'ABCDEFGHIJKLMNO'[i % SIZE] + (1 + Math.floor(i / SIZE));
const cells = Array.from({length: COUNT}, () => []);
const lines = [];
for (let i = 0; i < COUNT; i++) {
  for (const [dx, dy] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
    const x = i % SIZE + 4 * dx, y = Math.floor(i / SIZE) + 4 * dy;
    if (x >= SIZE || y < 0 || y >= SIZE) continue;
    const line = Array.from({length: 5}, (_, k) => i + k * (dx + SIZE * dy));
    for (const j of line) cells[j].push(lines.length);
    lines.push(line);
  }
}

function outcome(history) {
  if (!history.length) return null;
  const i = history.at(-1), board = new Int8Array(COUNT);
  history.forEach((m, t) => board[m] = t % 2 ? 1 : -1);
  for (const k of cells[i]) {
    if (lines[k].every(j => board[j] === board[i])) {
      return {winner: board[i], line: lines[k]};
    }
  }
  return history.length === COUNT ? {winner: 0, line: []} : null;
}

function search(history, depth = 3, prune = true) {
  const t = performance.now();
  const board = new Int8Array(COUNT);
  const whites = new Uint8Array(lines.length), blacks = new Uint8Array(lines.length);
  const weights = [0, 1, 6, 36, 216, WIN];
  const value = k => blacks[k] ? (whites[k] ? 0 : -weights[blacks[k]]) : weights[whites[k]];
  let score = 0, nodes = 1, cuts = 0, length = 0;
  function move(i, player, delta) {
    const counts = player > 0 ? whites : blacks;
    board[i] = delta === 1 ? player : 0;
    length += delta;
    let won = false;
    for (const k of cells[i]) {
      score -= value(k);
      counts[k] += delta;
      if (counts[k] === 5) won = true;
      score += value(k);
    }
    return won;
  }
  history.forEach((i, k) => move(i, k % 2 ? 1 : -1, 1));

  // Order immediate wins before blocks, then rank by open-window pressure.
  // Independent of alpha/beta so the unpruned tree is a reproducible baseline.
  function candidates(side) {
    const own = side === 1 ? whites : blacks, other = side === 1 ? blacks : whites;
    const options = [];
    for (let i = 0; i < COUNT; i++) {
      if (board[i]) continue;
      let rank = 0;
      for (const k of cells[i]) {
        if (!other[k] && own[k]) rank += own[k] === 4 ? 1e9 : 1.1 * weights[own[k]];
        if (!own[k] && other[k]) rank += other[k] === 4 ? 1e6 : weights[other[k]];
      }
      options.push({i, rank});
    }
    return options.sort((a, b) => b.rank - a.rank || a.i - b.i).slice(0, WIDTH);
  }

  function visit(i, side, remaining, alpha, beta) {
    nodes++;
    const won = move(i, side, 1);
    let best, path = [];
    if (won) best = side * (WIN + remaining); // Prefer earlier wins.
    else if (length === COUNT) best = 0;
    else if (!remaining) best = score;
    else {
      best = side === 1 ? Infinity : -Infinity;
      const options = candidates(-side);
      for (let n = 0; n < options.length; n++) {
        const child = visit(options[n].i, -side, remaining - 1, alpha, beta);
        if (side === 1 ? child.score < best : child.score > best) {
          best = child.score;
          path = child.path;
        }
        if (side === 1) beta = Math.min(beta, best);
        else alpha = Math.max(alpha, best);
        if (prune && beta <= alpha && n < options.length - 1) {
          cuts++;
          break;
        }
      }
    }
    move(i, side, -1);
    return {i, score: best, path: [i, ...path]};
  }
  if (!history.length || history.length % 2 !== 1 || outcome(history)) {
    throw new Error('Expected a nonterminal white-to-move position.');
  }
  // A full window per root candidate gives comparable scores, even for runners-up.
  const list = candidates(1).map(({i}) => visit(i, 1, depth - 1, -Infinity, Infinity));
  list.sort((a, b) => b.score - a.score || a.i - b.i);
  return {list, depth, prune, nodes, cuts, time: performance.now() - t};
}

if (typeof module !== 'undefined') module.exports = {search, outcome, coords, lines};
if (typeof document !== 'undefined') initPlay();

function initPlay() {
  const el = id => document.getElementById(id);
  const en = new URLSearchParams(location.search).get('lang') === 'en';
  const tr = (zh, english) => en ? english : zh;
  const lang = {
    home:'Compare', page:'Play', heading:'Play against Minimax',
    rule:'You play Black. Connect five or more stones in any direction to win.',
    newGame:'New game', back:'Exit preview', human:'You · Black', machine:'Search · White',
    last:'Last move', method:'Search settings', depth:'Depth', two:'2 plies', three:'3 plies',
    four:'4 plies', pruning:'α–β pruning', undo:'Undo', analysis:'White’s decision',
    nodes:'Nodes', cuts:'Cutoffs', time:'Time', how:'How are moves scored?',
    history:'Replay', prev:'Previous', next:'Next',
    branch:'Scrub to a position. Playing a different move or asking White to reply replaces the rest of the game.'
  };
  if (en) {
    document.documentElement.lang = 'en';
    document.title = 'GomokuLens · Play';
    el('language').href = './play.html';
    el('language').textContent = '中文';
    el('language').lang = 'zh-CN';
    el('home').href = './index.html?lang=en';
    document.querySelector('.brand').href = el('home').href;
    document.querySelectorAll('[data-i]').forEach(x => {
      if (lang[x.dataset.i]) x.textContent = lang[x.dataset.i];
    });
  }
  document.querySelector('[data-i=explain]').textContent = tr(
    '正分对白棋有利。每个连续五格只含白子时，1 至 4 子分别加 1、6、36、216 分。只含黑子则扣同样的分。每层最多保留攻防排名前 12 的落点，胜负只针对这棵候选树。各根候选独立搜索，2 层时不会触发剪枝。虚线棋子是模拟路线。',
    'Positive favors White. Each unblocked five-cell window with 1–4 stones adds 1, 6, 36 or 216 for White, or subtracts for Black. Search keeps up to 12 ranked moves per ply. Results apply only to this candidate tree. Each root move gets an independent search, so depth 2 has no cutoffs. Dashed stones show a simulated continuation.'
  );
  el('board').setAttribute('aria-label', tr('十五路棋盘', '15 by 15 board'));
  el('scrub').setAttribute('aria-label', tr('复盘手数', 'Move index'));
  let history = [], cursor = 0, reports = [], preview = null, busy = false, job = 0;
  const squares = [];
  for (let i = 0; i < COUNT; i++) {
    const button = document.createElement('button');
    button.className = [48,56,112,168,176].includes(i) ? 'star' : '';
    button.type = 'button';
    button.onclick = () => play(i);
    el('board').append(button);
    squares.push(button);
  }
  for (let i = 0; i < SIZE; i++) {
    for (const row of [true, false]) {
      const tag = document.createElement('span');
      tag.className = 'axis';
      const pos = 100 * (i + .5) / SIZE + '%';
      tag.style.left = row ? '-2%' : pos;
      tag.style.top = row ? pos : '-2%';
      tag.textContent = row ? i + 1 : coords(i)[0];
      el('board').append(tag);
    }
  }

  function play(i) {
    if (busy || preview || cursor % 2 || history.slice(0, cursor).includes(i)) return;
    const current = history.slice(0, cursor);
    if (outcome(current)) return;
    history = [...current, i];
    reports.length = cursor + 1;
    cursor++;
    if (outcome(history)) render();
    else reply();
  }

  function reply() {
    if (busy || !cursor) return;
    const base = cursor % 2 ? cursor : cursor - 1;
    const position = history.slice(0, base);
    if (outcome(position)) return;
    const ticket = ++job;
    busy = true;
    preview = null;
    render();
    setTimeout(() => {
      if (ticket !== job) return;
      const result = search(position, Number(el('depth').value), el('prune').checked);
      if (cursor % 2) {
        reports.length = base + 1;
        history = [...position, result.list[0].i];
        cursor++;
      }
      reports[base] = result;
      busy = false;
      render();
    }, 45);
  }

  function go(n) {
    job++;
    busy = false;
    preview = null;
    cursor = Math.max(0, Math.min(n, history.length));
    render();
  }

  function render() {
    const current = history.slice(0, cursor);
    const reportAt = cursor % 2 ? cursor : cursor - 1;
    const report = busy ? null : reports[reportAt];
    const end = outcome(current);
    const displayed = preview ? [...history.slice(0, reportAt), ...preview.path] : current;
    const visibleWin = outcome(displayed);
    const canPlay = !busy && !preview && !end && !(cursor % 2);
    el('status').textContent = preview ? tr('模拟路线', 'Projected line')
      : busy ? tr('白棋正在搜索…', 'White is searching…')
      : end ? (end.winner === 1 ? tr('白棋获胜','White wins') : end.winner === -1 ? tr('黑棋获胜','Black wins') : tr('和棋','Draw'))
      : cursor % 2 ? tr('复盘 · 等待白棋应对','Replay · White to move') : tr('轮到你 · 黑棋','Your turn · Black');
    el('turn').textContent = tr('第 ' + cursor + ' 手', 'Move ' + cursor) + (cursor ? ' · ' + coords(current.at(-1)) : '');
    el('previewNote').hidden = !preview;
    el('line').textContent = preview ? preview.path.map(coords).join(' → ') : '';
    squares.forEach((b,i) => {
      const n = displayed.indexOf(i);
      b.disabled = !canPlay || n !== -1;
      b.replaceChildren();
      b.setAttribute('aria-label', coords(i) + (n === -1 ? '' : n % 2 ? tr(' 白棋',' White') : tr(' 黑棋',' Black')));
      if (n === -1) return;
      const stone = document.createElement('i');
      stone.className = n % 2 ? 'white' : 'black';
      if (visibleWin?.line.includes(i)) stone.classList.add('win');
      if (preview && n >= reportAt) {
        stone.textContent = n - reportAt + 1;
        stone.classList.add('variation');
      } else if (n === displayed.length - 1) stone.classList.add('recent');
      b.append(stone);
    });
    el('undo').disabled = cursor === 0 || busy;
    el('suggest').disabled = busy || cursor === 0 || Boolean(end);
    el('suggest').textContent = cursor % 2 ? tr('让白棋应对', 'Play White') : tr('重新分析', 'Reanalyze');
    for (const id of ['depth','prune']) el(id).disabled = busy;
    el('prev').disabled = busy || cursor === 0;
    el('next').disabled = busy || cursor === history.length;
    el('scrub').disabled = busy || history.length === 0;
    el('scrub').max = history.length;
    el('scrub').value = cursor;
    el('position').textContent = cursor + ' / ' + history.length;
    el('history').replaceChildren();
    history.forEach((m,n) => {
      const b = document.createElement('button');
      b.textContent = (n+1) + ' · ' + coords(m);
      b.disabled = busy;
      b.setAttribute('aria-pressed', n+1 === cursor);
      b.className = n >= cursor ? 'future' : '';
      b.onclick = () => go(n+1);
      el('history').append(b);
    });
    const active = el('history').querySelector('[aria-pressed=true]');
    if (active) el('history').scrollTop = active.offsetTop - el('history').firstChild.offsetTop - 35;
    el('source').textContent = report ? tr('第 ' + (reportAt + 1) + ' 手', 'Move ' + (reportAt + 1)) +
      ' · d=' + report.depth + (report.prune ? ' · αβ' : ' · Minimax') : '';
    el('nodes').textContent = report ? report.nodes.toLocaleString() : '—';
    el('cuts').textContent = report ? report.cuts.toLocaleString() : '—';
    el('time').textContent = report ? report.time.toFixed(1) + ' ms' : '—';
    el('choices').replaceChildren();
    el('hint').textContent = report ? tr('点击候选点预览模拟路线。重新分析不会改动已落下的棋子。','Select a candidate to preview its line. Reanalysis keeps played stones in place.')
      : busy ? tr('正在比较候选点。','Comparing candidates…') : end ? tr('用下方棋谱回看。','Use Replay to revisit a position.')
      : tr('在棋盘落子后，这里会显示白棋的候选点和评分。','Play a move to see White’s candidates and scores.');
    if (report) report.list.slice(0, 4).forEach(row => {
      const b = document.createElement('button');
      b.setAttribute('aria-pressed', row === preview);
      const arrow = row.path.slice(1).map(coords).join(' → ');
      const v = Math.abs(row.score) >= WIN ? row.score > 0 ? tr('白胜','White wins') : tr('黑胜','Black wins') : (row.score > 0 ? '+' : '') + row.score;
      const label = document.createElement('strong'), path = document.createElement('span'), val = document.createElement('b');
      label.textContent = coords(row.i);
      path.textContent = arrow ? '→ ' + arrow : '';
      val.textContent = v;
      b.append(label,path,val);
      b.onclick = () => {preview = preview === row ? null : row; render()};
      el('choices').append(b);
    });
  }
  el('undo').onclick = () => {
    const n = cursor - (cursor % 2 ? 1 : 2);
    history.length = n;
    reports.length = n + 1;
    go(n);
  };
  el('prev').onclick = () => go(cursor - 1);
  el('next').onclick = () => go(cursor + 1);
  el('scrub').oninput = e => go(Number(e.target.value));
  el('suggest').onclick = reply;
  el('back').onclick = () => go(cursor);
  el('restart').onclick = () => {history = []; reports = []; go(0)};
  render();
}
