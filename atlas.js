// Every grid cell is a separate model run. Attention always refers to the unchanged model.
(async () => {
  'use strict';
  const id = (name) => document.getElementById(name);
  const put = (name, text) => {
    id(name).textContent = text;
  };
  const params = new URLSearchParams(location.search);
  const en = params.get('lang') === 'en',
    T = (zh, english) => (en ? english : zh);
  if (en) {
    document.documentElement.lang = 'en';
    document.title = 'GomokuLens · Head atlas';
    document.querySelectorAll('[data-en]').forEach((el) => (el.textContent = el.dataset.en));
    put('lang', '中文');
    id('lang').lang = 'zh-CN';
    id('play').href = './play.html?lang=en';
  }
  const bounded = (name, min, max, defaultValue) => {
    const x = Number(params.get(name));
    return params.has(name) && Number.isInteger(x) && x >= min && x <= max ? x : defaultValue;
  };
  const inGame = params.has('game') || params.has('position');
  if (inGame) {
    // A local scan can take time; keep this turn in navigation even while waiting.
    const swap = bounded('swap', 0, 1, 0);
    document.querySelector('.brand').href = id('home').href = link('index', { swap });
    id('qkvNav').href = link('index', { swap }, 'qkv');
    id('sweepNav').href = link('sweep', { swap });
    const otherLanguage = new URL(location.href);
    otherLanguage.searchParams.set('lang', en ? 'zh' : 'en');
    id('lang').href = otherLanguage.href;
  }
  const captures = inGame ? await GomokuDeep.load('atlas') : null;
  if (inGame && !captures) return;
  const samples = inGame ? captures.map((entry) => entry.sample) : GomokuSamples[0];
  const count = samples.length;
  const single = count === 1;
  const ply = samples[0].moves.length + 1;
  const turn = T('第 ' + ply + ' 手', 'Move ' + ply);
  const atlas = inGame
    ? { layers: 28, heads: 16, runs: captures.map((entry) => entry.atlas) }
    : GomokuAtlasData;
  const pairData = inGame
    ? { heads: GomokuPairsData.heads, runs: captures.map((entry) => entry.pairs) }
    : GomokuPairsData;
  const { runs, summary } = GomokuAtlasMath.analyze(atlas, samples);
  if (inGame) {
    document.body.classList.add('game-atlas');
    id('case').hidden = true;
    id('case').replaceChildren(new Option(turn, 1));
    id('swap').parentElement.hidden = single;
    id('peak').hidden = id('cases').hidden = id('flips').hidden = id('pairCases').hidden = single;
    document.querySelectorAll('.examples').forEach((el) => {
      el.hidden = true;
    });
    const orders = single ? T('1 种顺序', '1 order') : T('2 种顺序', '2 orders');
    const model = samples[0].modelType === 'causal' ? 'Qwen3' : 'Qwen3-Embedding';
    const label = model + ' · ' + turn + ' · ' + orders + ' · ';
    put(
      'singleSource',
      label +
        T(
          '28 层 × 16 个头 · ' + 448 * count + ' 次单头干预',
          '28 layers × 16 heads · ' + 448 * count + ' single-head runs',
        ),
    );
    put(
      'pairSource',
      label +
        T(
          '12 个头 · 66 种组合 · ' + 66 * count + ' 次双头干预',
          '12 heads · 66 pairs · ' + 66 * count + ' joint runs',
        ),
    );
    put('csv', T('导出 ' + 448 * count + ' 组数据 CSV ↓', 'Export ' + 448 * count + ' runs ↓'));
    put('pairsCsv', T('导出 ' + 66 * count + ' 组数据 CSV ↓', 'Export ' + 66 * count + ' runs ↓'));
    const readout = T(
      '百分比表示模型在三个候选之间的相对概率，无法用来估计胜率。',
      'Percentages are normalized over the three candidates. They do not predict win rates.',
    );
    put(
      'pairMethod',
      T(
        '448 个头可任选两个对照单独关闭的效果。联合实测覆盖 12 个头的 66 种组合，未测结果显示为横线。',
        'Compare any two single-head results. A dash marks pairs outside the 66 measured combinations of 12 heads. ',
      ) + readout,
    );
    put(
      'pairScope',
      T(
        '颜色只概括这一手中首选落点的变化，不能据此判定两个头在其他棋局中的分工。',
        'Colors summarize changes to the top move for this turn. Effects may differ on other boards.',
      ),
    );
    put(
      'singleScope',
      (single
        ? ''
        : T(
            '改选次数统计两种选项顺序下，关闭该头后模型改变首选的次数，颜色按 0 到 2 线性映射。',
            'Switches count changes of pick across the two orders. The linear scale runs from 0 to 2. ',
          )) + readout,
    );
  }
  const { search, bestOf, WIN } = GomokuSearch;
  const { draw, colors, names } = GomokuPosition;
  const results = samples.map((s) => search(s));
  const pct = (x) => (100 * x).toFixed(2) + '%';
  const tag = (k) => 'L' + summary[k].layer + ' · H' + summary[k].head;
  const move = (i, k) => samples[i].opts[runs[i][k].pick];
  const order = (i) => (i % 2 ? T('换序', 'Swapped') : T('原序', 'Original'));
  const scene = (i) => (inGame ? turn : id('case').options[Math.floor(i / 2)].textContent);
  const maxIndex = (values) => values.indexOf(Math.max(...values));
  const clean = (s) => s.replaceAll(' ', '·').replaceAll('\n', '↵');
  const tokenName = (j) => '#' + j + '「' + clean(samples[index].tokens[j]) + '」';
  let index =
    (inGame ? 0 : (bounded('p', 1, 4, 2) - 1) * 2) + bounded('swap', 0, single ? 0 : 1, 0);
  let k =
    (bounded('layer', 1, 28, inGame ? 14 : 1) - 1) * 16 +
    bounded('head', 1, 16, inGame ? 3 : 2) -
    1;
  let token = bounded(
    'token',
    0,
    samples[index].ids.length - 1,
    maxIndex(runs[index][k].attention),
  );
  let mode = ['token', 'flips'].includes(params.get('mode')) ? params.get('mode') : 'tv';
  if (single && mode === 'flips') mode = 'tv';
  let after = params.get('phase') !== 'before',
    reply = params.get('reply') === '1';
  let values, maximum, flipped, gridKey;
  let pinned = mode === 'token' || params.has('token');
  const cells = [],
    headLabels = [],
    layerLabels = [];
  const palettes = {
    tv: ['#f5f1fc', '#ddd2f5', '#af95e3', '#7953c7', '#3b1b81'],
    token: ['#eaf6f2', '#bfebe0', '#70c6b3', '#189885', '#075a50'],
    flips: ['#fcf4e8', '#f7dcc1', '#f6aa68', '#d65f29', '#8e300e'],
  };
  let paired = params.get('pair') === '1';
  if (paired && !inGame) k = 16 * (bounded('layer', 1, 28, 2) - 1) + bounded('head', 1, 16, 6) - 1;
  let peer =
    16 * (bounded('layer2', 1, 28, inGame ? 14 : 6) - 1) +
    bounded('head2', 1, 16, inGame ? 4 : 3) -
    1;
  if (peer === k) peer = k === 21 ? 82 : 21;
  let trial = ['base', 'first', 'second', 'both'].includes(params.get('trial'))
    ? params.get('trial')
    : 'both';
  function updatePair(next) {
    if (next.index !== undefined) index = next.index;
    k = next.a ?? k;
    peer = next.b ?? peer;
    trial = next.trial ?? trial;
    token = next.token ?? token;
    if (next.a !== undefined) reply = false;
    paired = true;
    render();
  }
  function openSingle(n) {
    previousPair = { index, a: k, b: peer, trial };
    k = n;
    paired = false;
    pinned = true;
    mode = 'token';
    after = true;
    render();
    document.querySelector('main').scrollIntoView({ block: 'start' });
  }
  const pairView = GomokuPairsView({
    pairData,
    inGame,
    id,
    T,
    put,
    tag,
    pct,
    names,
    colors,
    samples,
    runs,
    summary,
    scene,
    order,
    results,
    link,
    clean,
    update: updatePair,
    openSingle,
    download,
  });
  if (paired)
    token = bounded('token', 0, samples[index].ids.length - 1, pairView.maxGap(index, k, peer));
  let previousPair;
  id('pairTab').onclick = () => {
    if (paired) return;
    if (
      previousPair &&
      index === previousPair.index &&
      (previousPair.a === k || previousPair.b === k)
    )
      updatePair({ ...previousPair, token });
    else if (!inGame && index === 2 && k === 1) pairView.preset('win');
    else id('pinHead').click();
  };
  id('singleTab').onclick = () => {
    if (paired) openSingle(k);
  };
  id('pinHead').onclick = () => {
    const partner =
      k === 434 ? 106 : k === 106 ? 434 : k === 210 ? 211 : k === 211 ? 210 : k === 21 ? 82 : 21;
    updatePair({ a: k, b: partner, trial: 'both' });
    document.querySelector('main').scrollIntoView({ block: 'start' });
  };
  function link(page, fields = {}, hash = '') {
    const url = new URL('./' + page + '.html', location.href);
    if (en) url.searchParams.set('lang', 'en');
    for (const [name, value] of Object.entries(fields)) url.searchParams.set(name, value);
    if (inGame && page !== 'play') {
      url.searchParams.delete('p');
      GomokuDeep.carry(url);
    }
    url.hash = hash;
    return url;
  }
  function sync() {
    if (inGame) {
      const box = id(paired ? 'pairTokens' : 'tokens');
      // Bring a selected key into view inside long game prompts without moving the board.
      if (box.scrollHeight > box.clientHeight) {
        const key = box.children[token].getBoundingClientRect();
        const frame = box.getBoundingClientRect();
        if (key.top < frame.top || key.bottom > frame.bottom)
          box.scrollTop += key.top - frame.top - (frame.height - key.height) / 2;
      }
    }
    const { layer, head } = summary[k];
    const input = { p: Math.floor(index / 2) + 1, swap: index % 2 };
    const url = link('atlas', {
      ...input,
      layer,
      head,
      mode,
      ...(paired
        ? { pair: 1, layer2: summary[peer].layer, head2: summary[peer].head, trial, token }
        : { ...(pinned ? { token } : {}), phase: after ? 'after' : 'before' }),
      reply: Number(reply),
    });
    if (location.protocol !== 'file:') history.replaceState(null, '', url);
    const alt = new URL(url);
    alt.searchParams.set('lang', en ? 'zh' : 'en');
    id('lang').href = alt.href;
    id('home').href = id('compare').href = link('index', input);
    if (inGame) document.querySelector('.brand').href = id('home').href;
    const layerIndex = [1, 14, 28].indexOf(layer);
    const directQKV = layerIndex !== -1 && [3, 4].includes(head);
    const directSweep = layer === 14 && [3, 4].includes(head);
    id('sweep').hidden = !directSweep;
    id('qkv').hidden = !directQKV;
    const query = directQKV
      ? { layer: layerIndex, head, kj: token }
      : { layer: 1, head: 3, kj: token };
    id('qkv').href = id('qkvNav').href = link('index', { ...input, ...query }, 'qkv');
    if (paired && !id('twoQKV').hidden) id('qkvNav').href = id('twoQKV').href;
    id('sweep').href = id('sweepNav').href = link('sweep', {
      ...input,
      head: directSweep ? head : 4,
      keep: directSweep && (paired ? trial === 'first' : after) ? 0 : 100,
    });
    return url;
  }
  function textSpan(value) {
    const span = document.createElement('span');
    span.textContent = value;
    return span;
  }
  function initGrid() {
    const grid = id('matrix-grid');
    grid.append(textSpan('L/H'));
    for (let h = 1; h <= 16; h++) {
      const label = textSpan(h);
      headLabels.push(label);
      grid.append(label);
      id('head').add(new Option('H' + h, h));
    }
    for (let l = 1; l <= 28; l++) {
      const label = textSpan(l);
      layerLabels.push(label);
      grid.append(label);
      id('layer').add(new Option('L' + l, l));
      for (let h = 1; h <= 16; h++) {
        const b = document.createElement('button');
        const n = cells.length;
        b.dataset.k = n;
        b.onpointerenter = () => inspect(n);
        b.onclick = () => select(n);
        cells.push(b);
        grid.append(b);
      }
    }
    grid.onpointerleave = () => inspect(k);
    grid.onkeydown = (e) => {
      if (!e.target.matches('button')) return;
      const dx = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -16, ArrowDown: 16 }[e.key];
      if (!dx) return;
      e.preventDefault();
      if ((dx === 1 && k % 16 === 15) || (dx === -1 && k % 16 === 0)) return;
      select(Math.max(0, Math.min(k + dx, cells.length - 1)));
      cells[k].focus({ preventScroll: true });
      cells[k].scrollIntoView({ block: 'nearest' });
    };
  }
  function formatValue(value) {
    return mode === 'flips' ? value + ' / ' + count : pct(value);
  }
  function inspect(n) {
    const r = runs[index][n],
      s = samples[index];
    put(
      'inspect',
      tag(n) +
        '　' +
        formatValue(values[n]) +
        '　·　' +
        s.opts[r.base] +
        ' → ' +
        s.opts[r.pick] +
        (r.changed ? T('　改选', '  switched') : T('　首选不变', '  same pick')),
    );
  }
  function drawGrid() {
    // Keep a common scale within one map. Weights and TV use square-root color.
    const key = index + '-' + mode + (mode === 'token' ? '-' + token : '');
    if (gridKey === key) return;
    gridKey = key;
    const all = runs[index];
    values = all.map((r, n) =>
      mode === 'flips' ? summary[n].flips : mode === 'token' ? r.attention[token] : r.tv,
    );
    flipped = all
      .filter((r) => r.changed)
      .sort((a, b) => b.tv - a.tv)
      .map((r) => r.k);
    maximum = mode === 'flips' ? count : Math.max(...values);
    const palette = palettes[mode];
    document.body.dataset.mode = mode;
    for (const button of id('modes').children)
      button.setAttribute('aria-pressed', button.dataset.mode === mode);
    put(
      'metric',
      mode === 'flips'
        ? inGame
          ? T('两种顺序中首选改变的次数', 'Switches across both orders')
          : T('8 条输入中首选改变的次数', 'Switches across eight inputs')
        : mode === 'tv'
          ? T('当前输入 · 三项概率的总变差距离', 'This input · Total variation distance')
          : T('末词对 ' + tokenName(token) + ' 的权重', 'Attention to ' + tokenName(token)),
    );
    put('dots', T('● 本局改选 ', '● Switched here ') + flipped.length + ' / 448');
    id('scale').replaceChildren(textSpan('0'));
    const ramp = document.createElement('i');
    ramp.style.background = 'linear-gradient(90deg,' + palette.join(',') + ')';
    id('scale').append(ramp, textSpan(formatValue(maximum)));
    cells.forEach((b, n) => {
      const v = maximum ? values[n] / maximum : 0;
      const x = 4 * (mode === 'flips' ? v : Math.sqrt(v));
      const q = Math.min(3, Math.floor(x));
      const r = all[n];
      b.style.backgroundColor =
        'color-mix(in srgb,' +
        palette[q + 1] +
        ' ' +
        ((x - q) * 100).toFixed(2) +
        '%,' +
        palette[q] +
        ')';
      b.classList.toggle('switched', r.changed);
      b.classList.toggle('dark', x > 2.35);
      b.setAttribute(
        'aria-label',
        tag(n) +
          ' ' +
          formatValue(values[n]) +
          ' ' +
          samples[index].opts[r.base] +
          ' → ' +
          samples[index].opts[r.pick],
      );
    });
    id('next').disabled = !flipped.length;
    put(
      'next',
      flipped.length ? T('下一个改选的头 →', 'Next switch →') : T('此输入未改选', 'No switches'),
    );
  }
  function drawSelection() {
    const { layer, head } = summary[k];
    cells.forEach((b, n) => {
      if (n === k || b.tabIndex !== -1) {
        b.tabIndex = n === k ? 0 : -1;
        b.setAttribute('aria-pressed', n === k);
      }
    });
    headLabels.forEach((el, j) => el.classList.toggle('active', j + 1 === head));
    layerLabels.forEach((el, j) => el.classList.toggle('active', j + 1 === layer));
    for (const b of id('examples').children) {
      const same =
        k === Number(b.dataset.k) && (k === 1 ? index === 2 : index === 0 && token === 0);
      b.setAttribute('aria-pressed', same);
    }
    id('case').selectedIndex = Math.floor(index / 2);
    id('swap').checked = !!(index % 2);
    id('layer').value = layer;
    id('head').value = head;
    inspect(k);
  }

  function replay(pick) {
    const sample = samples[index],
      rows = results[index],
      entry = rows[pick],
      opt = bestOf(rows);
    const tie = rows.every((row) => row.v === opt.v);
    draw({ mount: id('board'), sample, rows, pick, withReply: reply, T });
    const wins = entry.now === WIN;
    const effect = wins
      ? T('白棋立即连五。', 'White wins in one.')
      : entry.v === -WIN
        ? T('漏防，黑下 ' + entry.reply + ' 即胜。', 'Black wins at ' + entry.reply + '.')
        : opt.now === WIN
          ? T('错过立即取胜的机会。', 'Misses a win in one.')
          : tie
            ? T('三个候选两步同分。', 'Search ties all three.')
            : rows.some((row) => row.v === -WIN)
              ? T('挡住黑棋的直接威胁。', 'Blocks the threat.')
              : entry.v === opt.v
                ? T('两步搜索中得分最高。', 'Top score in the two-ply search.')
                : T('两步搜索更看好其他落点。', 'Search favors another move.');
    put(
      'why',
      T('白下 ', 'White ') + entry.s + T('，搜索选 ', ' · Search ') + opt.s + '\n' + effect,
    );
    put(
      'reply',
      reply ? T('看候选', 'Choices') : wins ? T('看连五', 'Show win') : T('看应手', 'Reply'),
    );
    id('reply').setAttribute('aria-pressed', reply);
    put(
      'boardKey',
      reply
        ? wins
          ? T('红线标出白棋连五', 'Red line marks the win')
          : T('① 白棋落子　② 黑棋应手', '① White’s move　② Black’s reply')
        : T('实心圆为当前首选，方框为搜索落点', 'Filled disc = current pick · Square = search'),
    );
    id('handoff').href = link('play', { moves: [...sample.moves, entry.s].join(',') });
    put('handoff', wins ? T('复盘 ↗', 'Replay ↗') : T('执黑 ↗', 'Play ↗'));
  }
  function drawDecision() {
    const r = runs[index][k],
      sample = samples[index];
    const pick = after ? r.pick : r.base;
    put('selected', tag(k) + T('　关闭前后', '　Ablation'));
    put('distance', T('概率变化 ', 'Shift ') + pct(r.tv));
    replay(pick);
    id('before').setAttribute('aria-pressed', !after);
    id('after').setAttribute('aria-pressed', after);
    put(
      'verdict',
      r.changed
        ? sample.opts[r.base] + ' → ' + sample.opts[r.pick]
        : T('均选 ', 'Both pick ') + sample.opts[r.pick],
    );
    put('compare', T('对照原局 ↗', 'Original board ↗'));
    put('sweep', T('逐档干预 ↗', 'Scale head ↗'));
    put('qkv', T('看 QKV ↗', 'Inspect QKV ↗'));
    id('bars').replaceChildren(
      ...sample.opts.map((s, c) => {
        const row = document.createElement('div');
        row.className = 'line prob';
        const diff = 100 * (r.probs[c] - sample.probs[c]);
        const bar = document.createElement('i'),
          marker = document.createElement('i');
        bar.className = 'measure';
        marker.className = 'tick';
        bar.style.width = 100 * r.probs[c] + '%';
        bar.style.background = colors[c];
        marker.style.left = 100 * sample.probs[c] + '%';
        const name = textSpan(names[c] + '　' + s);
        name.style.color = colors[c];
        const before = textSpan(pct(sample.probs[c])),
          off = textSpan(pct(r.probs[c]));
        if (c === r.base) before.className = 'winner';
        if (c === r.pick) off.className = 'winner';
        row.append(
          name,
          before,
          off,
          textSpan((diff > 0 ? '+' : '') + diff.toFixed(2)),
          bar,
          marker,
        );
        return row;
      }),
    );
  }
  function drawTokens() {
    const row = runs[index][k],
      a = row.attention;
    const max = Math.max(...a);
    const box = id('tokens');
    if (box.dataset.index !== String(index)) {
      box.dataset.index = index;
      box.replaceChildren(
        ...samples[index].tokens.map((s, j) => {
          const button = document.createElement('button');
          button.textContent = clean(s);
          button.dataset.token = j;
          button.onclick = () => chooseToken(j);
          return button;
        }),
      );
    }
    Array.from(box.children).forEach((b, j) => {
      b.style.backgroundColor =
        'color-mix(in srgb,#087e70 ' + (6 + 64 * Math.sqrt(a[j] / max)) + '%,white)';
      b.style.color = a[j] / max > 0.6 ? 'white' : '#103b32';
      b.title = tokenName(j) + ' · ' + pct(a[j]);
      b.setAttribute('aria-label', b.title);
      b.setAttribute('aria-pressed', j === token);
      b.tabIndex = j === token ? 0 : -1;
    });
    const top = maxIndex(a);
    put(
      'tokenDetail',
      tokenName(token) +
        '　' +
        pct(a[token]) +
        (top === token
          ? T('　·　本头最高权重', '　·　Highest weight in this head')
          : T('　·　最高 ', '　·　Top ') + tokenName(top) + ' ' + pct(max)),
    );
  }
  function drawOther() {
    const stats = summary[k];
    if (single) {
      put('other', turn + ' · ' + T('单头实测', 'Single-head runs'));
      put(
        'note',
        T(
          '导出这一手 448 个头各自关闭后的概率、首选和最高权重词元。',
          'Export probabilities, picks and top tokens for all 448 heads on this turn.',
        ),
      );
      return;
    }
    put(
      'other',
      tag(k) +
        (inGame
          ? T('　两种顺序对照', ' across both orders')
          : T('　在 8 条输入上的表现', ' across eight inputs')),
    );
    put(
      'note',
      T(
        '关闭这个头后，' +
          count +
          ' 条输入中有 ' +
          stats.flips +
          ' 条改选，平均概率变化为 ' +
          pct(stats.mean) +
          '。点选一格，保留当前头并切换输入。',
        'Removing this head changes ' +
          stats.flips +
          ' of ' +
          count +
          ' picks. Mean shift is ' +
          pct(stats.mean) +
          '. Select a cell to switch inputs while holding the head fixed.',
      ),
    );
    const body = id('cases');
    body.replaceChildren(textSpan(''), textSpan(order(0)), textSpan(order(1)));
    for (let i = 0; i < count; i++) {
      if (i % 2 === 0) body.append(textSpan(scene(i)));
      const button = document.createElement('button');
      const r = runs[i][k];
      button.dataset.index = i;
      button.classList.toggle('changed', r.changed);
      button.setAttribute('aria-pressed', i === index);
      button.append(textSpan(samples[i].opts[r.base] + ' → ' + move(i, k)), textSpan(pct(r.tv)));
      button.onclick = () => {
        changeInput(i);
        document.querySelector('main').scrollIntoView({ block: 'start' });
      };
      body.append(button);
    }
  }
  function render() {
    document.body.classList.toggle('paired', paired);
    id('singleTab').setAttribute('aria-pressed', !paired);
    id('pairTab').setAttribute('aria-pressed', paired);
    document.title =
      'GomokuLens · ' + (paired ? T('双头对照', 'Joint ablations') : T('注意力图谱', 'Head atlas'));
    if (paired) {
      id('case').selectedIndex = Math.floor(index / 2);
      id('swap').checked = !!(index % 2);
      if (trial === 'both' && !pairView.recorded(index, k, peer)) trial = 'first';
      replay(pairView.render({ index, a: k, b: peer, trial, token }));
      sync();
      return;
    }
    drawGrid();
    drawSelection();
    drawDecision();
    drawTokens();
    drawOther();
    sync();
  }
  function select(n) {
    k = n;
    if (!pinned) token = maxIndex(runs[index][k].attention);
    render();
  }
  function chooseToken(j) {
    pinned = true;
    token = j;
    mode = 'token';
    render();
  }
  function changeInput(i) {
    if (paired) {
      const sameSpot = samples[i].ids[token] === samples[index].ids[token];
      updatePair({ index: i, token: sameSpot ? token : pairView.maxGap(i, k, peer) });
      return;
    }
    index = i;
    // A different tokenization may give the same index an unrelated meaning.
    pinned = mode === 'token';
    token = maxIndex(runs[i][k].attention);
    render();
  }
  id('tokens').onkeydown = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    chooseToken(Math.min(samples[index].ids.length - 1, Math.max(token + d, 0)));
    id('tokens').children[token].focus();
  };
  if (!inGame) id('case').onchange = (e) => changeInput(e.target.selectedIndex * 2 + (index % 2));
  if (!single) id('swap').onchange = () => changeInput(index ^ 1);
  id('layer').onchange = (e) => select(e.target.selectedIndex * 16 + (k % 16));
  id('head').onchange = (e) => select(16 * Math.floor(k / 16) + e.target.selectedIndex);
  for (const button of id('modes').children)
    button.onclick = () => {
      mode = button.dataset.mode;
      if (mode === 'token') pinned = true;
      render();
    };
  if (!inGame)
    for (const button of id('examples').children)
      button.onclick = () => {
        k = Number(button.dataset.k);
        index = k === 1 ? 2 : 0;
        pinned = k !== 1;
        token = pinned ? 0 : maxIndex(runs[index][k].attention);
        mode = pinned ? 'token' : 'tv';
        after = true;
        reply = false;
        render();
      };
  id('top').onclick = () => chooseToken(maxIndex(runs[index][k].attention));
  id('best').onclick = () => select(maxIndex(values));
  id('next').onclick = () => {
    if (flipped.length) select(flipped[(flipped.indexOf(k) + 1) % flipped.length]);
  };
  id('peak').onclick = () => {
    changeInput(summary[k].peak);
    document.querySelector('main').scrollIntoView({ block: 'start' });
  };
  id('before').onclick = () => {
    after = false;
    drawDecision();
    sync();
  };
  id('after').onclick = () => {
    after = true;
    drawDecision();
    sync();
  };
  id('reply').onclick = () => {
    reply = !reply;
    render();
  };
  id('share').onclick = async () => {
    const url = sync();
    const href =
      location.protocol === 'file:'
        ? 'https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html' + url.search
        : url.href;
    try {
      await navigator.clipboard.writeText(href);
      put('share', T('已复制', 'Copied'));
      setTimeout(() => put('share', T('复制链接', 'Copy link')), 1500);
    } catch {
      window.prompt(T('复制以下链接', 'Copy link'), href);
    }
  };
  id('csv').onclick = () => {
    const csv = [
      [
        inGame ? 'moves' : 'board',
        'reordered',
        'layer',
        'head',
        'A',
        'B',
        'C',
        'base_A',
        'base_B',
        'base_C',
        'off_A',
        'off_B',
        'off_C',
        'base_pick',
        'off_pick',
        'search',
        'tv',
        'changed',
        'top_token_index',
        'top_token_id',
        'top_token_weight',
      ],
    ];
    runs.forEach((run, i) => {
      const s = samples[i],
        best = bestOf(results[i]).s;
      for (const r of run) {
        const j = maxIndex(r.attention);
        csv.push([
          inGame ? s.moves.join(' ') : 1 + Math.floor(i / 2),
          i % 2,
          r.layer,
          r.head,
          ...s.opts,
          ...s.probs,
          ...r.probs,
          s.opts[r.base],
          s.opts[r.pick],
          best,
          r.tv,
          Number(r.changed),
          j,
          s.ids[j],
          r.attention[j],
        ]);
      }
    });
    download(csv, 'gomokulens-' + (inGame ? 'move-' + ply + '-' : '') + runs.length * 448 + '.csv');
  };
  function download(csv, filename) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(
      new Blob([csv.map((row) => row.join(',')).join('\r\n') + '\r\n'], {
        type: 'text/csv;charset=utf-8',
      }),
    );
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }
  initGrid();
  render();
})();
