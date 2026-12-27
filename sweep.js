// A recorded intervention is selected by input, head and retention. No interpolated predictions.
(async () => {
  'use strict';
  const id = (name) => document.getElementById(name);
  const set = (name, text) => {
    id(name).textContent = text;
  };
  const params = new URLSearchParams(location.search);
  const en = params.get('lang') === 'en',
    T = (zh, english) => (en ? english : zh);
  if (en) {
    document.documentElement.lang = 'en';
    document.title = 'GomokuLens · Attention head experiment';
    document.querySelectorAll('[data-en]').forEach((el) => (el.textContent = el.dataset.en));
    set('lang', '中文');
    id('lang').lang = 'zh-CN';
    id('play').href = './play.html?lang=en';
  }
  const deep = params.has('game') || params.has('position');
  const source = params.has('position') ? 'position' : 'game';
  if (deep) {
    id('case').hidden = true;
    id('swap').parentElement.hidden = true;
    id('cases').hidden = true;
    set('sweepOrigin', T('正在载入本手数据…', 'Loading this move…'));
    set('sweepSummary', T('本手实验', 'This move'));
    set('sweepSize', T('15 路全盘', '15 × 15 board'));
  }
  const records = deep ? await GomokuDeep.load('sweep') : null;
  if (deep && !records) return;
  const samples = deep ? records.map((entry) => entry.sample) : GomokuSamples[0];
  const { search, bestOf, WIN } = GomokuSearch;
  let groups;
  try {
    if (deep) {
      if (![1, 2].includes(records.length)) throw Error('Invalid candidate orders');
      for (const sample of samples) {
        GomokuLab.boardFor(sample.moves, sample.opts);
        if (
          sample.moves.join(',') !== samples[0].moves.join(',') ||
          !sample.opts.every((move) => samples[0].opts.includes(move))
        )
          throw Error('Inconsistent board or candidates');
      }
    }
    groups = samples.map((sample, k) =>
      [3, 4].map((h) =>
        deep
          ? GomokuSweepMath.forMove(records[k], h)
          : GomokuSweepMath.series(GomokuSweepData, sample, k, h),
      ),
    );
  } catch (error) {
    if (!deep) throw error;
    set(
      'sweepOrigin',
      T('当前棋局的干预数据无法核对。', 'Cannot verify the intervention data for this move.'),
    );
    for (const el of document.querySelectorAll('.lab,.overview,.heading .tools,main details'))
      el.hidden = true;
    return;
  }
  if (deep) {
    const move = samples[0].moves.length + 1;
    id('swap').parentElement.hidden = records.length === 1;
    set(
      'sweepOrigin',
      T(
        '白棋第 ' + move + ' 手 · 第 14 层 · 每组 21 次实测',
        'White move ' + move + ' · Layer 14 · 21 measured runs per head',
      ),
    );
    if (samples[0].modelType === 'causal')
      id('sweepMethod').textContent = T(
        '每次只改第 14 层的一个头。所有位置的输出在投影前乘同一系数，再运行后续层并读取 A、B、C 的模型分数。',
        'Scale one layer-14 head at all positions before the output projection. The remaining layers and language model head produce the A/B/C scores.',
      );
    id('sweepSearch').textContent = T(
      '搜索独立比较本手的三个白棋候选和黑棋的合法应手。',
      'Search independently evaluates these three White moves against legal Black replies.',
    );
  }
  const { names, colors } = GomokuPosition;
  const pct = (x) => (100 * x).toFixed(2) + '%';
  const fmt = (x) => (x === 0 ? '0' : Math.abs(x) < 0.0001 ? x.toExponential(2) : x.toFixed(5));
  const num = (name, n, fallback) => {
    const x = Number(params.get(name));
    return params.has(name) && Number.isInteger(x) && x >= 0 && x < n ? x : fallback;
  };
  let index =
    (deep ? 0 : 2 * (Math.max(1, num('p', 5, 2)) - 1)) +
    Number(samples.length > 1 && params.get('swap') === '1');
  let head = num('head', 5, 4) === 3 ? 3 : 4;
  const keep = num('keep', 101, 100);
  let step = groups[index][head - 3].points.findIndex((p) => p.scale === keep);
  if (step < 0) step = 20;
  let dim = num('dim', 128, -1),
    sample,
    run,
    rows,
    optimal,
    timer,
    withReply = false;
  function homeUrl() {
    const url = new URL('./index.html', location.href);
    if (en) url.searchParams.set('lang', 'en');
    if (deep) url.searchParams.set(source, params.get(source));
    else url.searchParams.set('p', 1 + Math.floor(index / 2));
    url.searchParams.set('swap', index % 2);
    return url;
  }
  function sync() {
    const url = new URL(location.href);
    const fields = {
      swap: index % 2,
      head,
      keep: run.points[step].scale,
      dim,
      reply: withReply ? 1 : 0,
    };
    if (deep) url.searchParams.delete('p');
    else fields.p = 1 + Math.floor(index / 2);
    for (const [k, value] of Object.entries(fields)) url.searchParams.set(k, value);
    if (location.protocol !== 'file:') history.replaceState(null, '', url);
    const lang = new URL(url);
    lang.searchParams.set('lang', en ? 'zh' : 'en');
    id('lang').href = lang.href;
    const back = homeUrl();
    id('home').href = back.href;
    if (deep) document.querySelector('nav .brand').href = back.href;
    const atlas = new URL('./atlas.html', location.href);
    atlas.search = back.search;
    atlas.searchParams.set('layer', 14);
    atlas.searchParams.set('head', head);
    id('atlasNav').href = id('atlasLink').href = atlas.href;
    for (const [k, v] of Object.entries({ layer: 1, head, dim, qi: sample.ids.length - 1 }))
      back.searchParams.set(k, v);
    back.hash = 'qkv';
    id('qkvNav').href = id('source').href = back.href;
    return url;
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    set('run', T('▶ 播放干预', '▶ Play sweep'));
  }
  function load(k, h, t, keepDimension = false) {
    stop();
    index = k;
    head = h;
    step = t;
    sample = samples[index];
    run = groups[index][head - 3];
    if (!keepDimension || dim < 0) dim = run.peak;
    rows = search(sample);
    optimal = bestOf(rows);
    id('case').selectedIndex = Math.floor(index / 2);
    id('swap').checked = Boolean(index % 2);
    Array.from(id('heads').children).forEach((b, n) =>
      b.setAttribute('aria-pressed', head === 3 + n),
    );
    set('strengthLabel', T('H' + head + ' 输出保留比例', 'H' + head + ' output retained'));
    set(
      'signal',
      T('末词 · 第 14 层 H' + head + ' 的 128 维输出', 'Final token · 128 outputs of L14 H' + head),
    );
    set('source', T('追溯原始 QKV ↗', 'Trace original QKV ↗'));
    set('choices', T('搜索选 ', 'Search picks ') + optimal.s);
    id('legend').innerHTML = sample.opts
      .map((move, c) => `<span style="--line:${colors[c]}"><b>${names[c]}</b> ${move}</span>`)
      .join('');
    id('cases')
      .querySelectorAll('button')
      .forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === index + '-' + head));
    const flips = run.flips.map((t) => {
      const lo = run.points[t],
        hi = run.points[t + 1];
      return (
        hi.scale + '% ' + sample.opts[hi.pick] + ' → ' + lo.scale + '% ' + sample.opts[lo.pick]
      );
    });
    id('transition').classList.toggle('has-switch', !!flips.length);
    set(
      'transition',
      flips.length
        ? T('首选变化区间　', 'Pick changes between samples · ') + flips.join('  /  ')
        : T('21 个实测点的首选都是 ', 'All 21 measured points select ') +
            sample.opts[run.points[20].pick],
    );
    id('jump').disabled = !flips.length;
    render();
  }
  function render() {
    const point = run.points[step],
      base = run.points[20],
      pick = point.pick;
    id('strength').value = 20 - step;
    id('strength').setAttribute('aria-valuetext', point.scale + '%');
    set('amount', point.scale + '%');

    set(
      'jump',
      !run.flips.length
        ? T('首选未变', 'No switch')
        : run.flips.includes(step)
          ? T('回到改选前', 'Before switch')
          : T('跳到改选点', 'After switch'),
    );
    const entry = rows[pick],
      tie = rows.every((r) => r.v === rows[0].v);
    const won = entry.now === WIN,
      lost = entry.v === -WIN;
    set(
      'move',
      T('模型首选　', 'Model pick · ') +
        (base.pick !== pick ? sample.opts[base.pick] + ' → ' : '') +
        entry.s,
    );
    set(
      'why',
      won
        ? T('白棋下在 ' + entry.s + '，立即连五。', 'White wins immediately at ' + entry.s + '.')
        : lost
          ? T(
              '白棋漏防，黑棋下 ' + entry.reply + ' 即可连五。',
              'Black can win at ' + entry.reply + ' on the next move.',
            )
          : optimal.now === WIN
            ? T(
                '白棋错过了在 ' + optimal.s + ' 直接获胜的机会。',
                'White missed an immediate win at ' + optimal.s + '.',
              )
            : tie
              ? T(
                  '三个候选的两步评分相同，搜索按坐标选点。',
                  'The three search scores tie. Coordinate order breaks the tie.',
                )
              : rows.some((r) => r.v === -WIN)
                ? T('白棋挡住了黑棋的直接威胁。', 'White blocks the immediate threat.')
                : T(
                    '黑棋最佳应手为 ' + entry.reply + '，两步后未分胜负。',
                    'Best reply for Black is ' + entry.reply + '. The game remains open.',
                  ),
    );
    set(
      'compactMove',
      T(
        '当前首选 ' + entry.s + '　·　搜索 ' + optimal.s,
        'Current pick ' + entry.s + ' · Search ' + optimal.s,
      ),
    );
    id('result').dataset.outcome = won ? 'win' : lost || optimal.now === WIN ? 'miss' : 'other';
    id('reply').setAttribute('aria-pressed', withReply);
    set(
      'reply',
      withReply
        ? T('显示候选', 'Show choices')
        : won
          ? T('看连五', 'Show win')
          : T('看黑棋应手', 'Show reply'),
    );
    const game = new URL('./play.html', location.href);
    if (en) game.searchParams.set('lang', 'en');
    game.searchParams.set('moves', [...sample.moves, entry.s].join(','));
    id('handoff').href = game.href;
    set('handoff', won ? T('复盘白胜 ↗', 'Replay win ↗') : T('接手黑棋 ↗', 'Play Black ↗'));
    id('rows').innerHTML = sample.opts
      .map((s, c) => {
        const delta = (point.probs[c] - base.probs[c]) * 100;
        return `<tr class="${c === pick ? 'picked' : ''}"><th scope="row"><b style="color:${colors[c]}">${names[c]}</b> ${s} ${c === pick ? '●' : ''}</th><td>${pct(base.probs[c])}</td><td>${pct(point.probs[c])}</td><td>${delta > 0 ? '+' : ''}${delta.toFixed(2)}</td><td>${point.logits[c].toFixed(3)}</td></tr>`;
      })
      .join('');
    GomokuPosition.draw({ mount: id('board'), sample, rows, pick, withReply, T, full: deep });
    plot();
    signal();
    sync();
  }
  function plot() {
    const w = Math.max(235, id('chart').clientWidth),
      h = w < 460 ? 201 : 224;
    const x = (t) => 39 + ((w - 58) * (20 - t)) / 20;
    const max = Math.max(...run.points.flatMap((p) => p.probs));
    const top = max <= 0.5 ? 0.5 : max <= 0.75 ? 0.75 : 1;
    const y = (p) => 16 + (h - 49) * (1 - p / top);
    const label = (x, y, text, anchor = 'middle') =>
      `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="11.5" fill="#566461">${text}</text>`;
    let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${T('候选概率随注意力头输出保留比例的变化', 'Option probabilities across recorded output scales')}">`;
    for (let l = 0; l <= top * 4; l++) {
      const f = l / 4;
      svg +=
        `<path d="M39 ${y(f)}H${w - 19}" stroke="#dce2df" stroke-width="1" />` +
        label(32, y(f) + 4, 100 * f + '%', 'end');
    }
    for (const t of [20, 15, 10, 5, 0]) svg += label(x(t), h - 10, 5 * t + '%');
    for (const t of run.flips)
      svg += `<rect x="${x(t + 1)}" y="${y(top)}" width="${x(t) - x(t + 1)}" height="${y(0) - y(top)}" fill="#f3b84b" fill-opacity="0.28"/>`;
    svg += `<path d="M${x(step)} ${y(top) - 6} V${y(0)}" stroke="#394441" stroke-dasharray="3 3" stroke-width="1.6"/>`;
    const winner = run.points[step].pick;
    for (const c of [...[0, 1, 2].filter((x) => x !== winner), winner]) {
      const color = colors[c];
      const line = run.points.map((p, t) => x(t) + ',' + y(p.probs[c])).join(' ');
      svg += `<polyline points="${line}" fill="none" stroke="${color}" stroke-width="2.3" stroke-linejoin="round"/>`;
      run.points.forEach((p, t) => {
        const r = step === t ? 4.8 : w < 400 ? 1.6 : 2.25;
        const shape =
          c === 0
            ? `<circle r="${r}"/>`
            : c === 1
              ? `<rect x="${-r}" y="${-r}" width="${r * 2}" height="${r * 2}"/>`
              : `<path d="M0 ${-r * 1.3} L${r * 1.2} ${r} H${-r * 1.2}Z"/>`;
        svg += `<g transform="translate(${x(t)} ${y(p.probs[c])})" fill="${color}" stroke="white" stroke-width="${step === t ? 1.5 : 0.55}">${shape}</g>`;
      });
    }
    id('chart').innerHTML = svg + '</svg>';
  }
  function signal() {
    const c = id('bars'),
      ctx = c.getContext('2d'),
      middle = c.height / 2;
    const max = Math.abs(run.output[run.peak]) || 1;
    const ratio = run.points[step].scale / 100;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = '#cccfcf';
    ctx.fillRect(0, middle - 1, c.width, 2);
    run.output.forEach((v, k) => {
      const h = (-v / max) * (middle - 3);
      ctx.fillStyle = '#c9ccd1';
      ctx.fillRect(k * 16 + 2, middle, 12, h);
      ctx.fillStyle = '#6947bc';
      ctx.fillRect(k * 16 + 2, middle, 12, h * ratio);
    });
    ctx.strokeStyle = '#122b26';
    ctx.lineWidth = 3;
    ctx.strokeRect(dim * 16 + 1.5, 2, 13, c.height - 4);
    id('dim').value = dim;
    set('dimNum', dim + ' / 127');
    const v = run.output[dim];
    set(
      'formula',
      'O[' +
        dim +
        ']   ' +
        fmt(v) +
        ' × ' +
        ratio.toFixed(2) +
        ' ≈ ' +
        fmt(Math.fround(v * Math.fround(ratio))),
    );
  }
  function go(t) {
    stop();
    step = Math.min(20, Math.max(0, t));
    render();
  }
  function overview() {
    const changed = groups.flat().filter((x) => x.flips.length).length;
    set(
      'summary',
      T(
        '4 个棋局 × 2 种选项顺序 × 2 个头，共 16 组。其中 ' +
          changed +
          ' 组出现首选变化。点选格子查看对应实测点。',
        '4 boards × 2 orders × 2 heads. The pick changes in ' +
          changed +
          ' of 16 series. Select a cell to inspect its measurements.',
      ),
    );
    const table = document.createElement('table');
    const labels = en
      ? ['Block', 'Win in one', 'Gap', 'Opening']
      : ['挡横线', '抢先成五', '堵斜线', '开局'];
    const heading = table.createTHead().insertRow();
    [T('干预对象', 'Condition'), ...labels].forEach((label) => {
      const th = document.createElement('th');
      th.textContent = label;
      th.scope = 'col';
      heading.append(th);
    });
    const body = table.createTBody();
    for (const h of [3, 4])
      for (const swapped of [0, 1]) {
        const tr = body.insertRow();
        const th = document.createElement('th');
        th.textContent = 'H' + h + ' · ' + (swapped ? T('换序', 'Swapped') : T('原序', 'Original'));
        th.scope = 'row';
        tr.append(th);
        for (let k = 0; k < 4; k++) {
          const i = k * 2 + swapped;
          const { points, flips } = groups[i][h - 3];
          const move = (t) => samples[i].opts[points[t].pick];
          const target = flips[0] ?? 0;
          const button = document.createElement('button');
          button.textContent = move(20) + (flips.length ? ' → ' + move(target) : '');
          button.classList.toggle('changed', flips.length > 0);
          button.dataset.id = i + '-' + h;
          button.title = th.textContent + ' · ' + labels[k] + ' · ' + points[target].scale + '%';
          button.setAttribute('aria-label', button.title + ' ' + button.textContent);
          button.onclick = () => {
            withReply = false;
            load(i, h, target);
            document.querySelector('main').scrollIntoView({ block: 'start' });
          };
          tr.insertCell().append(button);
        }
      }
    id('cases').append(table);
  }
  id('run').onclick = () => {
    if (timer) {
      stop();
      return;
    }
    if (step === 0) step = 20;
    else step--;
    render();
    if (!step) return;
    set('run', T('Ⅱ 暂停', 'Ⅱ Pause'));
    timer = setInterval(() => {
      step--;
      render();
      if (step <= 0) stop();
    }, 450);
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stop();
  });
  id('jump').onclick = () => {
    const t = run.flips[0];
    if (t !== undefined) go(step === t ? t + 1 : t);
  };
  id('strength').oninput = (e) => go(20 - Number(e.target.value));
  id('full').onclick = () => go(20);
  id('off').onclick = () => go(0);
  id('reply').onclick = () => {
    stop();
    withReply = !withReply;
    render();
  };
  id('chart').onclick = (e) => {
    const r = id('chart').getBoundingClientRect();
    go(20 - Math.round(((e.clientX - r.left - 39) * 20) / (r.width - 58)));
  };
  if (!deep)
    id('case').onchange = (e) => load(e.target.selectedIndex * 2 + (index % 2), head, step);
  id('swap').onchange = () => {
    if (samples.length > 1) load(index ^ 1, head, step);
  };
  for (const [k, b] of Array.from(id('heads').children).entries())
    b.onclick = () => load(index, k + 3, step);
  id('dim').oninput = (e) => {
    dim = Number(e.target.value);
    signal();
    sync();
  };
  id('bars').onclick = (e) => {
    const box = e.target.getBoundingClientRect();
    dim = Math.max(0, Math.min(127, Math.floor(((e.clientX - box.left) * 128) / box.width)));
    signal();
    sync();
  };
  id('share').onclick = async () => {
    stop();
    const url = sync();
    const share =
      location.protocol === 'file:'
        ? 'https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html' + url.search
        : url.href;
    try {
      await navigator.clipboard.writeText(share);
      set('share', T('已复制', 'Copied'));
      setTimeout(() => set('share', T('复制实验链接', 'Copy link')), 1600);
    } catch {
      window.prompt(T('复制以下链接', 'Copy this link'), share);
    }
  };
  id('export').onclick = () => {
    const csv = [
      [
        'input',
        'reordered',
        'layer',
        'head',
        'retained_pct',
        'A',
        'B',
        'C',
        'logit_A',
        'logit_B',
        'logit_C',
        'prob_A',
        'prob_B',
        'prob_C',
        'pick',
        'search',
        ...(deep ? ['moves'] : []),
      ],
    ];
    for (const p of run.points.slice().reverse())
      csv.push([
        deep ? source + '-' + (sample.moves.length + 1) : Math.floor(index / 2) + 1,
        index % 2,
        14,
        head,
        p.scale,
        ...sample.opts,
        ...p.logits,
        ...p.probs,
        sample.opts[p.pick],
        optimal.s,
        ...(deep ? [sample.moves.join(' ')] : []),
      ]);
    const link = document.createElement('a');
    link.href = URL.createObjectURL(
      new Blob([csv.map((row) => row.join(',')).join('\r\n') + '\r\n'], {
        type: 'text/csv;charset=utf-8',
      }),
    );
    link.download =
      'gomokulens-run-' +
      (deep ? source + '-' + (sample.moves.length + 1) + '-order-' : '') +
      index +
      '-L14-H' +
      head +
      '.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1500);
  };
  if (deep)
    set(
      'summary',
      T(
        '导出当前棋局、选项顺序与所选注意力头的全部 21 个实测点。',
        'Export all 21 measurements for this position, order and head.',
      ),
    );
  else overview();
  withReply = params.get('reply') === '1';
  load(index, head, step, true);
  let lastWidth;
  new ResizeObserver(() => {
    const width = id('chart').clientWidth;
    if (lastWidth !== width) {
      lastWidth = width;
      plot();
    }
  }).observe(id('chart'));
})();
