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

const MAX_RECORD = 8192;
function parseRecord(text) {
  if (typeof text !== 'string' || text.length > MAX_RECORD) throw new Error('size');
  if (!text.trim()) return [];
  const parts = text.trim().replace(/\s*[,，]\s*/g, ',').split(/,|\s+/);
  if (parts.length > COUNT) throw new Error('size');
  const moves = [], occupied = new Set();
  for (const token of parts) {
    const at = moves.length + 1;
    if (outcome(moves)) throw new Error('finished ' + at);
    if (!/^[A-Oa-o](?:[1-9]|1[0-5])$/.test(token)) throw new Error('invalid ' + at);
    const i = token.toUpperCase().charCodeAt(0) - 65 + SIZE * (Number(token.slice(1)) - 1);
    if (occupied.has(i)) throw new Error('duplicate ' + at);
    occupied.add(i);
    moves.push(i);
  }
  return moves;
}

function linkFor(page, moves, english) {
  // Never share the user's local drive, path or arbitrary URL parameters.
  const base = new URL(page);
  const pathname = base.protocol === 'file:' ? './play.html' : base.origin + base.pathname;
  return pathname + '?moves=' + moves.map(coords).join(',') + (english ? '&lang=en' : '');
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

function readProbe(data, moves, opts, kind) {
  const same = (a,b) => Array.isArray(a) && a.length === b.length && b.every((x,i) => x === a[i]);
  const p = data?.probs;
  if (!same(data?.opts, opts) || opts.length !== 3 ||
      (data.moves !== undefined && !same(data.moves, moves)) ||
      (data.modelType !== undefined && data.modelType !== kind) ||
      !Array.isArray(p) || p.length !== 3 ||
      p.some(v => !Number.isFinite(v) || v < 0 || v > 1) ||
      Math.abs(p[0] + p[1] + p[2] - 1) > .0001) {
    throw Error('invalid-model-result');
  }
  const best = p.indexOf(Math.max(...p));
  return {kind, opts, probs: p, best, i: parseRecord(opts[best])[0]};
}

if (typeof module !== 'undefined') module.exports = {search, outcome, coords, lines, parseRecord, linkFor, readProbe};
if (typeof document !== 'undefined') initPlay();

function initPlay() {
  const el = id => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const en = params.get('lang') === 'en';
  const tr = (zh, english) => en ? english : zh;
  const lang = {
    home:'Compare', page:'Play', heading:'Play against Minimax',
    rule:'You play Black. Connect five or more stones in any direction to win.',
    newGame:'New game', back:'Exit preview', human:'You · Black', machine:'Search · White',
    last:'Last move', method:'Search settings', depth:'Depth', two:'2 plies', three:'3 plies',
    four:'4 plies', pruning:'α–β pruning', undo:'Undo', analysis:'White’s decision',
    nodes:'Nodes', cuts:'Cutoffs', time:'Time', how:'How are moves scored?',
    history:'Replay', prev:'Previous', next:'Next',
    branch:'Select a move or drag the slider under the board. Play a new move or ask White to reply from that position.',
    records:'Import / Export', share:'Copy position link', close:'Close', numbers:'Move numbers', analyse:'Analyze position',
    qwen:'Local Qwen · 3 choices', cancel:'Stop waiting',
    qwenHelp:'When enabled, the model chooses White’s move from three tactical candidates. Search scores are independent.',
    probNote:'Probabilities within these three options, not win rates.',
    latest:'Latest', forkText:'Continuing here replaces all later moves.', fork:'Continue here',
    recordHelp:'Black moves first. Enter A1–O15 coordinates separated by spaces, newlines or commas. Import replaces the game. White responds automatically to an unfinished Black move.',
    readFile:'Read TXT', download:'Save TXT', copyText:'Copy moves', apply:'Import', manual:'Copy link manually'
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
  let localKind = null, pending = null;
  el('qwen').checked = false;
  const localEnabled = () => Boolean(localKind && el('qwen').checked);
  async function checkLocal() {
    if (location.hostname !== '127.0.0.1' || location.protocol !== 'http:') return;
    try {
      const res = await fetch('/api/status', {mode:'same-origin', redirect:'error', cache:'no-store'});
      if (!res.ok) return;
      const status = await res.json();
      if (status?.ready !== true || !['embedding', 'causal'].includes(status.modelType)) return;
      localKind = status.modelType;
      el('kind').textContent = localKind === 'causal' ? tr('生成模型','Causal') : tr('嵌入模型','Embedding');
      el('qwenControl').hidden = false;
      render();
    } catch { /* A static server has no local model. */ }
  }
  function cancel() {
    job++;
    pending?.abort();
    pending = null;
    busy = false;
  }
  const currentMoves = () => history.slice(0, cursor);
  let noticeTimer;
  function notify(text, error = false) {
    clearTimeout(noticeTimer);
    el('notice').textContent = text;
    el('notice').hidden = !text;
    el('notice').classList.toggle('error', error);
    if (!error && text) noticeTimer = setTimeout(() => notify(''), 5500);
  }
  function fault(error) {
    const [reason, at] = error.message.split(' ');
    const prefix = at ? tr('第 ' + at + ' 手', 'Move ' + at + ' · ') : '';
    const detail = {
      invalid: tr('坐标无效，请使用 A1 至 O15。', 'Invalid coordinate. Use A1 to O15.'),
      finished: tr('已超出终局，请移除多余落子。', 'The game has already ended. Remove subsequent moves.'),
      duplicate: tr('重复占用已有位置。', 'That intersection is already occupied.'),
      size: tr('棋谱过长。最多 225 手。', 'Record too long. Maximum 225 moves.'),
      repeated: tr('链接只能包含一个 moves 参数。', 'The link must contain a single moves parameter.')
    };
    return prefix + (detail[reason] || tr('无法读取棋谱。', 'Unable to read the record.'));
  }
  function load(moves) {
    cancel();
    history = moves;
    reports = [];
    cursor = moves.length;
    preview = null;
    if (cursor % 2 && !outcome(moves)) reply();
    else render();
  }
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
    for (const edge of ['left', 'right', 'top', 'bottom']) {
      const row = edge === 'left' || edge === 'right';
      const tag = document.createElement('span');
      tag.className = 'axis';
      tag.setAttribute('aria-hidden','true');
      const pos = 100 * (i + .5) / SIZE + '%';
      tag.style.left = row ? (edge === 'left' ? '-2%' : '102%') : pos;
      tag.style.top = row ? pos : (edge === 'top' ? '-2%' : '102%');
      tag.textContent = row ? i + 1 : coords(i)[0];
      el('board').append(tag);
    }
  }

  function play(i) {
    if (busy || preview || cursor % 2 || history.slice(0, cursor).includes(i)) return;
    const current = history.slice(0, cursor);
    if (outcome(current)) return;
    notify('');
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
    if (outcome(currentMoves())) return;
    const useModel = localEnabled() && cursor % 2 === 1;
    if (useModel && base > 221) {
      notify(tr('模型三选一最多支持 221 手。请关闭 Qwen 后让搜索应对。',
        'The local model supports up to 221 moves. Turn off Qwen and choose Play White to continue.'), true);
      render();
      return;
    }
    notify('');
    const ticket = ++job;
    const controller = useModel ? new AbortController() : null;
    pending = controller;
    busy = true;
    preview = null;
    render();
    setTimeout(async () => {
      if (ticket !== job) return;
      const result = search(position, Number(el('depth').value), el('prune').checked);
      if (useModel) {
        const timeout = setTimeout(() => controller.abort(), 45000);
        try {
          const moves = position.map(coords), opts = GomokuLab.shortlist(moves);
          const res = await fetch('/api/probe', {
            method:'POST', mode:'same-origin', redirect:'error', signal:controller.signal,
            headers:{'Content-Type':'application/json'}, body:JSON.stringify({moves, opts})
          });
          if (!res.ok) throw Error('probe');
          result.model = readProbe(await res.json(), moves, opts, localKind);
        } catch {
          if (ticket !== job) return;
          pending = null;
          busy = false;
          notify(tr('模型未返回有效结果，白棋尚未落子。请重试，或关闭 Qwen 后点击“让白棋应对”。',
            'No valid model result. White has not moved. Retry or turn off Qwen and choose Play White.'), true);
          render();
          return;
        } finally { clearTimeout(timeout); }
        if (ticket !== job) return;
        pending = null;
      }
      if (cursor % 2) {
        reports.length = base + 1;
        history = [...position, result.model?.i ?? result.list[0].i];
        cursor++;
      } else {
        // Reanalyze the last position without rewriting who actually moved.
        result.model = reports[base]?.model;
      }
      reports[base] = result;
      busy = false;
      render();
    }, 45);
  }

  function go(n) {
    cancel();
    notify('');
    preview = null;
    cursor = Math.max(0, Math.min(n, history.length));
    render();
  }

  function render() {
    const current = history.slice(0, cursor);
    const reportAt = cursor % 2 ? cursor : cursor - 1;
    const report = busy || cursor % 2 === 1 ? null : reports[reportAt];
    const end = outcome(current);
    const displayed = preview ? [...history.slice(0, reportAt), ...preview.path] : current;
    const visibleWin = outcome(displayed);
    const canPlay = !busy && !preview && !end && !(cursor % 2);
    el('language').href = linkFor(location.href, current, !en);
    el('fork').hidden = busy || Boolean(preview) || cursor === history.length;
    el('latest').disabled = busy || cursor === history.length;
    const qwen = localEnabled();
    el('cancelProbe').hidden = !pending;
    el('qwen').disabled = busy && !pending;
    document.querySelector('[data-i=heading]').textContent = qwen ? tr('与本地 Qwen 对弈','Play against local Qwen') : tr('与搜索算法对弈','Play against Minimax');
    document.querySelector('[data-i=machine]').textContent = qwen ? tr('Qwen · 白棋','Qwen · White') : tr('搜索 · 白棋','Search · White');
    el('lab').hidden = !localKind || busy || Boolean(preview) || reportAt < 1 || reportAt > 221 || (Boolean(end) && cursor % 2 === 1);
    if (!el('lab').hidden) {
      const data = current.slice(0, reportAt).map(coords).join(',');
      el('analyse').href = './index.html?moves=' + data + (en ? '&lang=en' : '');
      el('labHelp').textContent = cursor % 2
        ? tr('在决策对照中分析当前局面的白棋应对。','Compare White’s replies to this position.')
        : tr('回退一手，分析白棋落子前的局面。','Analyze the position one move before White played.');
    }
    for (const id of ['records', 'share']) el(id).disabled = busy || Boolean(preview);
    el('status').textContent = preview ? tr('模拟路线', 'Projected line')
      : pending ? tr('等待本地 Qwen…', 'Waiting for Qwen…')
      : busy ? tr('白棋正在搜索…', 'White is searching…')
      : end ? (end.winner === 1 ? tr('白棋获胜','White wins') : end.winner === -1 ? tr('黑棋获胜','Black wins') : tr('和棋','Draw'))
      : cursor % 2 ? tr('等待白棋应对','White to move') : tr('轮到你 · 黑棋','Your turn · Black');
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
      } else {
        if (n === displayed.length - 1) stone.classList.add('recent');
        if (el('numbers').checked) {
          stone.classList.add('numbered');
          stone.textContent = n + 1;
          if (n >= 99) stone.classList.add('wide');
        }
      }
      b.append(stone);
    });
    el('undo').disabled = cursor === 0 || busy;
    el('suggest').disabled = busy || cursor === 0 || Boolean(end);
    el('suggest').textContent = cursor % 2 ? tr('让白棋应对', 'Play White') : tr('重新分析', 'Reanalyze');
    if (cursor % 2 && qwen) el('suggest').textContent = tr('让 Qwen 应对','Play Qwen');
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
    const model = report?.model;
    el('modelReport').hidden = !model;
    el('modelScores').replaceChildren();
    el('modelDecision').textContent = '';
    if (model) {
      el('modelDecision').textContent = tr('Qwen 落子 ','Qwen played ') + coords(model.i);
      model.probs.forEach((v,i) => {
        const option = document.createElement('span');
        option.className = model.best === i ? 'best' : '';
        option.textContent = model.opts[i] + ' ' + (100*v).toFixed(1) + '%';
        el('modelScores').append(option);
      });
    }
    el('searchPick').hidden = !report;
    el('searchPick').textContent = report ? tr('搜索推荐 ','Search pick ') + coords(report.list[0].i) : '';
    el('nodes').textContent = report ? report.nodes.toLocaleString() : '—';
    el('cuts').textContent = report ? report.cuts.toLocaleString() : '—';
    el('time').textContent = report ? report.time.toFixed(1) + ' ms' : '—';
    el('choices').replaceChildren();
    el('hint').textContent = report ? tr('点击候选点预览模拟路线。重新分析不会改动已落下的棋子。','Select a candidate to preview its line. Reanalysis keeps played stones in place.')
      : busy ? tr('正在比较候选点。','Comparing candidates…') : end ? tr('用下方棋谱回看。','Use Replay to revisit a position.')
      : cursor ? (cursor % 2 ? tr('点击“让白棋应对”计算下一手。', 'Choose Play White to calculate the reply.')
        : tr('点击“重新分析”可检查上一手白棋的候选路线。', 'Reanalyze to inspect White’s last move.'))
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
  el('latest').onclick = () => go(history.length);
  el('cancelProbe').onclick = () => {
    if (!pending) return;
    go(cursor);
    notify(tr('已取消等待，白棋尚未落子。','Stopped waiting. White has not moved.'));
  };
  el('qwen').onchange = () => {
    if (pending) el('cancelProbe').click();
    else { notify(''); render(); }
  };
  el('numbers').onchange = render;
  el('branch').onclick = () => {
    if (cursor % 2) return reply();
    history = currentMoves();
    reports.length = cursor + 1;
    render();
  };
  el('scrub').oninput = e => go(Number(e.target.value));
  el('suggest').onclick = reply;
  el('back').onclick = () => go(cursor);
  el('restart').onclick = () => {notify(''); load([])};
  el('share').onclick = async () => {
    const value = linkFor(location.href, currentMoves(), en);
    try {
      await navigator.clipboard.writeText(value);
      notify(location.protocol === 'file:'
        ? tr('已复制相对链接，请从同一项目目录打开。', 'Copied relative link. Open from the same project folder.')
        : tr('已复制当前局面的链接。', 'Position link copied.'));
    } catch {
      el('manualText').value = value;
      el('manual').showModal();
      el('manualText').select();
    }
  };
  el('closeManual').onclick = () => el('manual').close();
  const input = el('recordInput');
  const message = el('recordMessage');
  el('records').onclick = () => {
    input.value = currentMoves().map(coords).join(' ');
    message.textContent = '';
    el('recordDialog').showModal();
    input.select();
  };
  input.oninput = () => { message.textContent = ''; };
  el('closeRecords').onclick = () => el('recordDialog').close();
  el('readFile').onclick = () => el('recordFile').click();
  el('recordFile').onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = '';
    try {
      if (file.size > MAX_RECORD) throw new Error('size');
      input.value = await file.text();
      message.textContent = '';
    } catch (error) { message.textContent = fault(error); }
  };
  async function useText(action) {
    message.textContent = '';
    let moves;
    try {
      moves = parseRecord(input.value);
      if (!moves.length) {
        message.textContent = tr('请输入至少一个坐标。', 'Enter at least one coordinate.');
        return;
      }
    } catch (error) { message.textContent = fault(error); return; }
    const text = moves.map(coords).join(' ');
    if (action === 'load') {
      el('recordDialog').close();
      notify(tr('已导入 ' + moves.length + ' 手。', 'Imported ' + moves.length + ' moves.'));
      load(moves);
    } else if (action === 'copy') {
      input.value = text;
      try {
        await navigator.clipboard.writeText(text);
        message.textContent = tr('已复制棋谱。', 'Moves copied.');
      } catch {
        input.select();
        message.textContent = tr('已选中棋谱，请手动复制。', 'Moves selected. Copy them manually.');
      }
    } else {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text + '\n'], {type:'text/plain;charset=utf-8'}));
      a.download = 'gomoku-' + moves.length + '.txt';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
  }
  el('import').onclick = () => useText('load');
  el('copyRecord').onclick = () => useText('copy');
  el('export').onclick = () => useText('download');
  try {
    if (params.getAll('moves').length > 1) throw new Error('repeated');
    load(parseRecord(params.get('moves') || ''));
  } catch (error) {
    load([]);
    notify(fault(error), true);
  }
  checkLocal();
}
