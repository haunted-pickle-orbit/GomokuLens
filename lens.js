(async () => {
  'use strict';
  const root = document.getElementById('duel15'),
    q = (s) => root.querySelector(s),
    el = (k) => q('#d15-' + k);
  const { key, WIN, search, bestOf, transform } = GomokuSearch,
    abc = 'ABC',
    letters = 'ABCDEFGHIJKLMNO';
  const params = new URLSearchParams(location.search);
  const en = params.get('lang') === 'en',
    T = (zh, english) => (en ? english : zh);
  const english = {
    '关闭 L14 · H3': 'Ablate L14 · H3',
    决策对照: 'Compare',
    干预实验: 'Head experiment',
    注意力图谱: 'Head atlas',
    人机对弈: 'Play',
    对局复盘: 'Replay',
    '同一盘棋，白棋下在哪？': 'One board. Where should White play?',
    '试下候选点，检查黑棋的反击。换个问法，观察首选是否改变。':
      'Try a move, inspect the reply, then reorder the same choices.',
    '01　挡住横线': '01  Block a four',
    '02　白棋抢先': '02  Win in one',
    '03　补上斜线': '03  Find the gap',
    '04　第一手应对': '04  Opening',
    原始棋盘: 'Original',
    '顺时针 90°': 'Rotate 90°',
    左右镜像: 'Mirror',
    调换选项顺序: 'Reorder choices',
    共同输入: 'Position',
    '○ 模型首选': '○ Model',
    '□ 搜索首选': '□ Search',
    'A / B / C 候选': 'A / B / C options',
    '模型 · 预测字母': 'Model · score letters',
    提示词末尾: 'Last tokens',
    '↓　最后一个 Token · 前 24 维': '↓ Last token · first 24 dimensions',
    '↓　字母得分 → Softmax → 概率': '↓ Logits → Softmax → Probabilities',
    '仅在三个候选字母间归一化，数值不代表胜率。':
      'Normalized over A/B/C only. These are not win probabilities.',
    '搜索 · 推演应对': 'Search · test replies',
    注意力分布: 'Attention',
    '走完两步，棋局怎么变？': 'After two plies',
    白方视角: 'White’s perspective',
    '原始提示词、模型分数与搜索评分规则': 'Prompt, model readout and scoring rules',
    '对每个横、竖或斜向的连续五格窗口，如果只有白棋，按棋子数 1、2、3、4 分别加 1、6、36、216 分；只有黑棋时扣同样的分。其余窗口记 0。成五直接判胜负。白棋限选三个点，黑棋遍历所有空点。同分按列、行升序选点。':
      'Each horizontal, vertical or diagonal five-cell window containing only white stones adds 1, 6, 36 or 216 points for 1–4 stones. Black-only windows subtract the same amounts. Mixed and empty windows score zero. Five wins immediately. White has three candidates. Black checks all empty points. Ties break by column, then row.',
    载入本地实验数据: 'Import a local experiment',
    '使用 experiments/infer.py 生成 8 条记录的 JSON 文件。数据仅在当前页面处理，刷新即可恢复内置示例。':
      'Select a JSON file with eight records from experiments/infer.py. Processing stays in this tab. Reload to restore the built-in examples.',
    '复现实验 ↗': 'Reproduce ↗',
  };
  if (en) {
    document.documentElement.lang = 'en';
    document.title = 'GomokuLens · Model vs search';
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const n = walker.currentNode;
      if (Object.hasOwn(english, n.data.trim().replace(/[\r\n\t ]+/g, ' ')))
        n.data = english[n.data.trim().replace(/[\r\n\t ]+/g, ' ')];
    }
    document.getElementById('lang').textContent = '中文';
    document.getElementById('lang').lang = 'zh-CN';
    document.getElementById('play').href = './play.html?lang=en';
    document.getElementById('replayDemo').href = './play.html?game=1&at=8&tab=qkv&lang=en';
    document.getElementById('to-sweep').href = './sweep.html?lang=en';
    document.getElementById('atlasNav').href = './atlas.html?lang=en';
  }
  const safe = (t) =>
    String(t)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;');
  const wideSize = (label, width) => (label.length > 8 && width < 82 ? 11 : 13);
  const score = (v) =>
    v === WIN
      ? T('白胜', 'White wins')
      : v === -WIN
        ? T('黑胜', 'Black wins')
        : (v > 0 ? '+' : '') + v;
  const views = GomokuSamples.slice();
  let view = 0;
  let scene = 0,
    swap = false,
    layer = 1,
    preview = -1,
    d,
    R,
    pick,
    ai,
    alg;
  const hue = 'var(--ai)',
    green = 'var(--algo)',
    textCol = 'var(--fg)',
    muted = 'var(--weak)',
    bg = 'var(--bg)',
    light = 'var(--guide)';
  const pct = (v) => (100 * v).toFixed(1) + '%';
  const txt = (x, y, t, color = textCol, size = 12, weight = 400) =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" fill="' +
    color +
    '" font-size="' +
    size +
    '" font-weight="' +
    weight +
    '" text-anchor="middle">' +
    t +
    '</text>';
  const id = (s) => document.getElementById(s);
  const local = location.hostname === '127.0.0.1' && location.protocol === 'http:';
  let replay = 0,
    step = 0,
    reply = true,
    liveRows = null;
  const trialPath = () => GomokuLab.frames(R, pick, d.opts.indexOf(alg));
  function pause() {
    clearInterval(replay);
    replay = 0;
    id('tour').textContent = T('▶ 演示两条路线', '▶ Compare lines');
  }
  function moveStep() {
    const frames = trialPath();
    step = (step + 1) % frames.length;
    const frame = frames[step];
    preview = frame.i;
    reply = frame.reply;
    if (step === frames.length - 1) pause();
    paintTrial();
    save();
  }
  id('tour').onclick = () => {
    if (replay) {
      pause();
      return;
    }
    if (step >= trialPath().length - 1 || step === 0) {
      step = 0;
      moveStep();
    }
    if (step < trialPath().length - 1) {
      replay = setInterval(moveStep, 1700);
      id('tour').textContent = T('Ⅱ 暂停', 'Ⅱ Pause');
    }
  };
  id('step').onclick = () => {
    pause();
    moveStep();
  };
  function syncStatus() {
    const a = R[preview],
      same = ai === alg,
      tie = R.every((x) => x.v === R[0].v);
    const who = a
      ? a.s === ai && a.s === alg
        ? T('共同选择', 'Both')
        : a.s === ai
          ? T('模型路线', 'Model')
          : a.s === alg
            ? T('搜索路线', 'Search')
            : T('其他路线', 'Alternative')
      : tie
        ? T('搜索同分', 'Search tie')
        : same
          ? T('选择一致', 'Agreement')
          : T('选点分歧', 'Disagreement');
    id('match').textContent = who;
    const test = R[pick];
    const info =
      test.v === -WIN
        ? T(
            '白下 ' + ai + '，黑下 ' + test.reply + ' 就能获胜。',
            'After White ' + ai + ', Black wins at ' + test.reply + '.',
          )
        : test.now === WIN
          ? T('白下 ' + ai + ' 就能连五。', 'White wins at ' + ai + '.')
          : bestOf(R).now === WIN
            ? T(
                '搜索发现白棋下 ' + alg + ' 可立即获胜。',
                'Search finds an immediate win at ' + alg + '.',
              )
            : tie
              ? T(
                  '三个候选得分相同，搜索按坐标顺序选点。',
                  'All three moves tie. Search breaks ties by coordinate.',
                )
              : T(
                  '模型选 ' + ai + '，搜索选 ' + alg + '。',
                  'Model picks ' + ai + '; search picks ' + alg + '.',
                );
    id('why').textContent = !a
      ? info
      : T('白 ' + a.s, 'White ' + a.s) +
        (a.reply && reply ? T(' → 黑 ', ' → Black ') + a.reply : '') +
        ' · ' +
        (reply || !a.reply ? score(a.v) : T('等待黑方应手', 'Awaiting Black'));
    if (!replay)
      id('tour').textContent =
        step > 0 && step < trialPath().length - 1
          ? T('▶ 继续', '▶ Resume')
          : same
            ? T('▶ 演示应对', '▶ Replay')
            : T('▶ 演示分歧', '▶ Compare lines');
    id('step').textContent =
      step === trialPath().length - 1 ? T('回到原局', 'Reset') : T('下一步 →', 'Next →');
    const move = a?.s ?? alg;
    const link = new URL('./play.html', location.href);
    link.searchParams.set('moves', [...d.moves, move].join(','));
    if (en) link.searchParams.set('lang', 'en');
    id('carry').href = link.href;
    id('carry').textContent = T('白走 ' + move + ' 后接手黑棋 ↗', 'Play after ' + move + ' ↗');
    if (R.find((t) => t.s === move).now === WIN)
      id('carry').textContent = T('复盘白胜局 ↗', 'Replay win ↗');
    id('share').hidden = view > 3;
    id('share').textContent = T('复制链接', 'Copy link');
    id('share').onclick = async () => {
      try {
        await navigator.clipboard.writeText(shareUrl);
        id('share').textContent = T('已复制', 'Copied');
      } catch {
        window.prompt(T('复制以下链接', 'Copy this link'), shareUrl);
      }
    };
    document
      .querySelectorAll('#matrix button')
      .forEach((b) =>
        b.setAttribute('aria-pressed', b.dataset.addr === view + ':' + (scene * 2 + Number(swap))),
      );
  }
  let tokenIndex = -1;
  function tokenInfo() {
    const focus = q('#token-focus');
    const j = tokenIndex;
    focus.hidden = j < 0;
    if (j < 0) return;
    focus.replaceChildren();
    const b = document.createElement('b');
    b.textContent = '#' + j + '「' + d.tokens[j] + '」 · ID ' + d.ids[j];
    focus.append(b);
    d.attn.forEach((weights, k) => {
      const t = document.createElement('span');
      t.textContent = layerTitle(layers()[k]) + '  ' + (weights[j] * 100).toFixed(2) + '%';
      if (layer === k) t.className = 'ai strong';
      focus.append(t);
    });
    if (view < 4 || (view === 5 && d.qkv)) {
      const link = document.createElement('a');
      link.href = '#qkv';
      link.textContent = T('查看这列的 QKV ↓', 'Inspect this key in QKV ↓');
      link.onclick = () => GomokuQKV.focusKey(j);
      focus.append(link);
    }
  }
  let shareUrl = '';
  const summary = GomokuLab.summary(views);
  function report() {
    id('goto-matrix').textContent = T('实验结果', 'Results');
    id('summary-heading').textContent = T(
      '32 次推理，哪些选择变了？',
      'What changed across 32 runs?',
    );
    id('summary-note').textContent = T(
      '每对格子是同一局面的原顺序与换序结果。点击坐标，回到对应局面。',
      'Each pair shows the same position before and after reordering. Select a point to inspect that run.',
    );
    id('summary-legend').textContent = T(
      '✓ 找到唯一战术点　× 错过战术点　· 开局无唯一解。命中只统计前三题，换序变化统计全部四题。',
      '✓ Forced move found　× Missed　· No unique opening. Hits exclude the opening. Flips count all four pairs.',
    );
    const fmt = (v) =>
      [
        T('原局', 'Original'),
        T('旋转 90°', 'Rotate 90°'),
        T('左右镜像', 'Mirror'),
        T('关闭 L14 H3', 'Ablate L14 H3'),
      ][v];
    const labels = en
      ? ['Condition', 'Block', 'Win', 'Gap', 'Opening', 'Hits', 'Flips']
      : ['实验条件', '挡四', '成五', '补斜线', '开局', '命中', '换序变化'];
    const table = document.createElement('table');
    const header = table.createTHead().insertRow();
    labels.forEach((s) => {
      const th = document.createElement('th');
      th.textContent = s;
      header.append(th);
    });
    const body = table.createTBody();
    summary.forEach(({ cells, hits, flips }, v) => {
      const row = body.insertRow();
      row.insertCell().textContent = fmt(v);
      for (let j = 0; j < 4; j++) {
        const td = row.insertCell();
        for (const cell of cells.slice(j * 2, j * 2 + 2)) {
          const b = document.createElement('button');
          b.dataset.addr = v + ':' + cell.k;
          b.className = cell.correct === null ? 'neutral' : cell.correct ? 'right' : 'wrong';
          b.textContent = (cell.correct === null ? '· ' : cell.correct ? '✓ ' : '× ') + cell.p;
          b.title =
            fmt(v) +
            ' · ' +
            labels[j + 1] +
            ' · ' +
            (cell.k % 2 ? T('换序', 'Reordered') : T('原顺序', 'Original')) +
            ' · ' +
            cell.p;
          b.setAttribute('aria-label', b.title);
          b.onclick = () => {
            view = v;
            scene = j;
            swap = !!(cell.k % 2);
            preview = -1;
            refresh();
            save();
            window.scrollTo(0, 0);
          };
          td.append(b);
        }
      }
      row.insertCell().textContent = hits + '/6';
      row.insertCell().textContent = flips + '/4';
    });
    id('matrix').replaceChildren(table);
    id('csv').onclick = () => {
      const rows = [
        'condition,position,reordered,pick,original_coordinate,forced_hit,order_changed',
      ];
      for (const { cells } of summary)
        for (const c of cells)
          rows.push(
            [
              ['base', 'rotate90', 'mirror', 'L14H3'][c.v],
              Math.floor(c.k / 2) + 1,
              Boolean(c.k % 2),
              c.p,
              c.pos,
              c.correct ?? 'NA',
              c.changed,
            ].join(','),
          );
      const url = URL.createObjectURL(new Blob([rows.join('\r\n')], { type: 'text/csv' }));
      const link = document.createElement('a');
      link.href = url;
      link.download = 'gomokulens-32.csv';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 2500);
    };
    id('server-note').innerHTML =
      T('想分析自己的棋局？', 'Explore your own positions. ') +
      '<a href="https://github.com/haunted-pickle-orbit/GomokuLens/blob/main/experiments/LIVE.md">' +
      T('启动本地 Qwen 推理 ↗', 'Run Qwen locally ↗') +
      '</a>';
  }
  async function initLive() {
    if (!local) return;
    let status;
    try {
      const r = await fetch('/api/status', {
        mode: 'same-origin',
        redirect: 'error',
        cache: 'no-store',
      });
      if (!r.ok) return;
      status = await r.json();
      if (!status.ready) return;
    } catch {
      return;
    }
    id('live').hidden = false;
    id('moves-label').textContent = T(
      '本地推理 · 黑先，轮到白棋',
      'Local inference · White to play',
    );
    id('options-label').textContent = T('三个候选点（留空自动选）', '3 options (blank for auto)');
    const btn = id('run'),
      note = id('probe-status');
    btn.textContent = T('运行本地模型', 'Run local model');
    id('moves').value = params.get('moves') || d.moves.join(' ');
    const errors = {
      turn: T(
        '请输入 1 至 221 个落子，最后一手为黑棋。',
        'Enter an odd number of moves from 1 to 221.',
      ),
      coordinates: T('坐标范围为 A1–O15。', 'Use coordinates A1–O15.'),
      candidates: T('请输入三个候选点，或留空。', 'Enter three candidates or leave blank.'),
      finished: T('棋局已结束。', 'Game already over.'),
      duplicate: T('已有棋子和候选点不能重复。', 'Moves and choices must be distinct.'),
    };
    id('probe').onsubmit = async (e) => {
      e.preventDefault();
      if (btn.disabled) return;
      btn.disabled = true;
      try {
        const moves = GomokuLab.parse(id('moves').value);
        let opts = GomokuLab.parse(id('options').value);
        const automatic = !opts.length;
        GomokuLab.boardFor(moves, opts);
        if (automatic) opts = GomokuLab.shortlist(moves);
        const pair = [];
        for (const choices of [opts, [opts[2], opts[0], opts[1]]]) {
          note.textContent = T('计算中 ', 'Running ') + (pair.length + 1) + '/2…';
          const res = await fetch('/api/probe', {
            mode: 'same-origin',
            redirect: 'error',
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ moves, opts: choices, qkv: true }),
            signal: AbortSignal.timeout(90000),
          });
          if (!res.ok) throw Error('probe');
          const sample = await res.json();
          if (
            JSON.stringify(sample.moves) !== JSON.stringify(moves) ||
            JSON.stringify(sample.opts) !== JSON.stringify(choices) ||
            !sample.probs?.every(Number.isFinite)
          )
            throw Error('probe');
          pair.push(sample);
        }
        liveRows = pair;
        if (!el('view').querySelector('[value="live"]'))
          el('view').add(new Option(T('实时推理', 'Local run'), 'live'));
        view = 5;
        preview = -1;
        swap = false;
        refresh();
        save();
        note.textContent =
          (automatic
            ? T('攻防启发式筛选', 'Heuristic shortlist')
            : T('手动指定', 'Manual choices')) +
          ' · ' +
          opts.join(' / ') +
          ' · ' +
          T('已计算两种顺序', 'Both orders evaluated');
      } catch (err) {
        note.textContent =
          errors[err.message] ||
          T('推理失败，请检查本机服务。', 'Check the local server and try again.');
      } finally {
        btn.disabled = false;
      }
    };
    if (params.has('moves'))
      note.textContent = T('已载入棋谱。点击运行可分析此局。', 'Moves loaded. Run to analyze.');
  }

  function board() {
    const box = q('.figure'),
      w = box.clientWidth || 330,
      sizeOfGrid = view === 5 ? 15 : 11,
      offset = view === 5 ? 1 : -1,
      unit = w / (sizeOfGrid + 1),
      xy = (k) => [((k % 15) + offset) * unit, (Math.floor(k / 15) + offset) * unit];
    const warm = '#f4d6a6',
      wire = 'color-mix(in srgb,var(--fg) 40%,var(--bg))';
    let s = '<rect width="' + w + '" height="' + w + '" rx="10" fill="' + warm + '"/>';
    for (let i = 1; i <= sizeOfGrid; i++) {
      const t = i * unit;
      s +=
        '<path d="M' +
        unit +
        ' ' +
        t +
        'H' +
        sizeOfGrid * unit +
        ' M' +
        t +
        ' ' +
        unit +
        'V' +
        sizeOfGrid * unit +
        '" stroke="' +
        wire +
        '" stroke-width=".8"/>';
      s +=
        txt(t, unit * 0.55, letters[i - offset], muted, 11) +
        txt(unit * 0.45, t + 4, i + 1 - offset, muted, 11);
    }
    for (const id of ['D4', 'L4', 'H8', 'D12', 'L12']) {
      const [x, y] = xy(key(id));
      s += '<circle cx="' + x + '" cy="' + y + '" r="2.4" fill="' + muted + '"/>';
    }
    const stone = (id, white, trial) => {
      const [x, y] = xy(key(id)),
        r = unit * 0.404;
      if (x < unit || x > unit * (sizeOfGrid + 0.01) || y < unit || y > (sizeOfGrid + 0.01) * unit)
        return '';
      return (
        '<circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="' +
        r +
        '" fill="' +
        (white ? 'var(--whiteStone)' : 'var(--blackStone)') +
        '" stroke="var(--blackStone)" stroke-width="1"/>' +
        (trial
          ? txt(
              x,
              y + 4,
              white ? '1' : '2',
              white ? 'var(--blackStone)' : 'var(--whiteStone)',
              12,
              600,
            )
          : '')
      );
    };
    d.moves.forEach((id, i) => {
      s += stone(id, i % 2, false);
    });
    d.opts.forEach((id, j) => {
      const [x, y] = xy(key(id)),
        r = unit * 0.37;
      if (j === preview) return;
      if (preview >= 0 && reply && id === R[preview].reply) return;
      s +=
        '<circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="' +
        r +
        '" fill="' +
        bg +
        '" stroke="' +
        wire +
        '" stroke-dasharray="2 2"/>';
      if (id === alg)
        s +=
          '<rect x="' +
          (x - r * 1.18) +
          '" y="' +
          (y - r * 1.18) +
          '" width="' +
          2.36 * r +
          '" height="' +
          2.36 * r +
          '" rx="2" stroke="' +
          green +
          '" stroke-width="2.4" fill="none"/>';
      if (id === ai)
        s +=
          '<circle cx="' +
          x +
          '" cy="' +
          y +
          '" r="' +
          r * 0.93 +
          '" stroke="' +
          hue +
          '" stroke-width="2.3" fill="none"/>';
      s +=
        txt(x, y + 4, abc[j], textCol, 12, 600) +
        '<circle data-choice="' +
        j +
        '" cx="' +
        x +
        '" cy="' +
        y +
        '" r="' +
        unit * 0.48 +
        '" fill="transparent" style="cursor:pointer"/>';
    });
    if (preview >= 0) {
      const a = R[preview];
      s += stone(a.s, true, true);
      if (a.reply && reply) s += stone(a.reply, false, true);
      if (a.line && (!a.reply || reply)) {
        const p = xy(a.line[0]),
          t = xy(a.line[4]);
        s +=
          '<path d="M' +
          p.join(' ') +
          ' L' +
          t.join(' ') +
          '" stroke="var(--focus)" stroke-linecap="round" stroke-width="3" opacity=".85"/>';
      }
    }
    box.innerHTML =
      '<svg width="100%" height="' +
      w +
      '" style="--blackStone:#242527;--whiteStone:#ffffff" role="img" aria-label="Gomoku: ' +
      d.moves.join(' ') +
      T('，模型 ', ' Model ') +
      ai +
      T('，搜索 ', ' Search ') +
      alg +
      '">' +
      s +
      '</svg>';
  }
  function tree() {
    const box = q('.trace'),
      w = box.clientWidth || 280,
      span = w / 3,
      mid = w / 2;
    let wires = '',
      nodes = '';
    function node(x, y, b, h, label, col, active) {
      nodes +=
        '<rect x="' +
        (x - b / 2) +
        '" y="' +
        (y - h / 2) +
        '" width="' +
        b +
        '" height="' +
        h +
        '" rx="7" stroke="' +
        (active ? green : light) +
        '" stroke-width="' +
        (active ? 2 : 1) +
        '" fill="color-mix(in srgb,' +
        (active ? green : textCol) +
        ' ' +
        (active ? 14 : 3) +
        '%,' +
        bg +
        ')"/>';
      nodes += txt(x, y + 4, label, col, wideSize(label, b), active ? 600 : 400);
    }
    node(mid, 23, 115, 34, T('MAX  选 ', 'MAX  ') + alg, 'var(--accentB)', true);
    R.forEach((a, i) => {
      const x = span * (i + 0.5),
        chosen = a.s === alg,
        col = chosen ? 'var(--accentB)' : textCol,
        branch = chosen ? green : 'color-mix(in srgb,var(--fg) 30%,var(--bg))',
        b = Math.min(84, span - 6);
      wires +=
        '<path d="M' +
        mid +
        ' 40 L' +
        x +
        ' 80 M' +
        x +
        ' 110 V137 M' +
        x +
        ' 173 V221" fill="none" stroke="' +
        branch +
        '" stroke-width="' +
        (chosen ? 2.5 : 1.4) +
        '"/>';
      node(x, 95, b, 30, abc[i] + ' · ' + a.s, col, chosen);
      if (preview === i)
        nodes +=
          '<rect x="' +
          (x - b / 2 - 2) +
          '" y="77" width="' +
          (b + 4) +
          '" height="36" rx="8" stroke="var(--focus)" stroke-width="2" fill="none"/>';
      if (a.n) {
        node(x, 155, b, 36, a.n + T(' 种应手', ' replies'), col, chosen);
        nodes += '<rect x="' + (x - 25) + '" y="185" width="50" height="22" fill="' + bg + '"/>';
        nodes += txt(x, 200, T('黑 ', 'B ') + a.reply, muted, 12);
      } else node(x, 155, b, 36, T('已成五', 'Five!'), col, chosen);
      node(x, 237, b, 32, score(a.v), col, chosen);
    });
    box.innerHTML =
      '<svg width="100%" height="260" role="img" aria-label="Minimax">' + wires + nodes + '</svg>';
  }

  function showMove(i) {
    pause();
    step = 0;
    reply = true;
    preview = i;
    paintTrial();
    save();
  }
  function controls() {
    const trials = en
      ? ['Reset', 'Try A', 'Try B', 'Try C']
      : ['原局', '试下 A', '试下 B', '试下 C'];
    el('try').innerHTML = trials
      .map((t, i) => '<button aria-pressed="' + (preview === i - 1) + '">' + t + '</button>')
      .join('');
    el('try')
      .querySelectorAll('button')
      .forEach((b, i) => (b.onclick = () => showMove(i - 1)));
    el('layer').innerHTML = layers()
      .map((v, i) => '<button aria-pressed="' + (i === layer) + '">' + layerTitle(v) + '</button>')
      .join('');
    el('layer')
      .querySelectorAll('button')
      .forEach(
        (b, i) =>
          (b.onclick = () => {
            layer = i;
            attention();
            save();
          }),
      );
  }
  const layers = () => d.layers || [1, 14, 28],
    layerTitle = (n) => T('第 ' + n + ' 层', 'L' + n);
  function model() {
    el('ai').textContent = ai;
    el('alg').textContent = alg;
    el('n').textContent =
      view === 5
        ? T(
            '全盘 · 白走第 ' + (d.moves.length + 1) + ' 手',
            'Full board · Move ' + (d.moves.length + 1),
          )
        : T(
            '15 路局部 · 白走第 ' + (d.moves.length + 1) + ' 手',
            '15×15 crop · Move ' + (d.moves.length + 1),
          );
    el('hist').textContent = T('黑先　', 'Black first · ') + d.moves.join(' → ');
    el('num').textContent = d.tokens.length + T(' 个 Token', ' tokens');
    el('modelname').textContent =
      view >= 4
        ? (d.modelType === 'causal' ? 'Qwen3 · LM head' : 'Qwen3 · embedding') +
          (view === 5
            ? GomokuDeep.fromGame
              ? T(' · 实测复盘', ' · Recorded')
              : T(' · 实时计算', ' · Live')
            : T(' · 导入数据', ' · Imported'))
        : 'Qwen3-Embedding-0.6B · ' + T('实测回放', 'Replay');
    q('.tok').innerHTML =
      '…' +
      d.tokens
        .slice(-5)
        .map((t) => '<span>' + safe(t) + '</span>')
        .join('');
    q('.vlist').innerHTML = d.vectors
      .map((v, i) => {
        const scale = Math.max(1e-12, ...v.map(Math.abs));
        return (
          '<span>' +
          (i ? layerTitle(layers()[i - 1]) : T('词向量', 'Input')) +
          '</span><div class="vector">' +
          v
            .map(
              (x, k) =>
                '<i title="[' +
                k +
                '] ' +
                x.toPrecision(4) +
                '" style="background:color-mix(in srgb,' +
                (x > 0 ? hue : 'var(--focus)') +
                ' ' +
                (7 + (93 * Math.abs(x)) / scale) +
                '%,var(--bg))"></i>',
            )
            .join('') +
          '</div>'
        );
      })
      .join('');
    el('bars').innerHTML = d.probs
      .map(
        (p, i) =>
          '<div class="prob ' +
          (pick === i ? 'strongest' : '') +
          '"><span>' +
          abc[i] +
          ' ' +
          d.opts[i] +
          '</span><div class="duo"><span class="small">' +
          d.logits[i].toFixed(2) +
          '</span><div style="flex:1" class="track"><i style="width:' +
          pct(p) +
          '"></i></div></div><span class="end">' +
          pct(p) +
          '</span></div>',
      )
      .join('');
    const n = R.reduce((sum, a) => sum + a.n, 0);
    el('count').textContent = T(
      'Minimax · 白走 1 手，黑应 1 手',
      'Minimax · White move, Black reply',
    );
    el('rule').textContent = T(
      '共检查 ' + n + ' 个黑方应手。每列取白方最低分（MIN），再从三列中选最高分（MAX）。',
      n +
        ' replies checked. Minimize White’s score in each branch, then choose the highest minimum.',
    );
    el('raw').textContent = d.prompt;
    el('attn').textContent = T(
      '最后位置对输入序列的注意力，取 ' + (d.heads || 16) + ' 个头的均值。颜色按本层最大值缩放。',
      'Final position, averaged over ' +
        (d.heads || 16) +
        ' heads. Intensity scaled to the layer maximum.',
    );
    el('values').textContent =
      (d.modelType === 'causal'
        ? T(
            '取语言模型输出头对 A、B、C 的原始分数。',
            'Scores come from the language model head for A/B/C. ',
          )
        : T(
            '将最后位置的 ' +
              (d.dim || 1024) +
              ' 维向量与 A、B、C 的词嵌入做点积。这是嵌入模型的教学实验。',
            'The last ' +
              (d.dim || 1024) +
              '-dimensional vector is projected onto the input embeddings for A/B/C. This is an embedding probe. ',
          )) +
      T(
        '上方色带显示最后位置的前 24 维，每行独立缩放，紫正橙负。注意力权重不能单独证明某个词导致了落子。',
        'Each strip shows its first 24 dimensions, scaled per row. Purple is positive, orange negative. Attention alone does not establish causation.',
      );
  }
  const tokenFocus = document.createElement('div');
  tokenFocus.id = 'token-focus';
  tokenFocus.setAttribute('aria-live', 'polite');
  q('.heat').after(tokenFocus);
  function attention() {
    q('.vlist')
      .querySelectorAll('span')
      .forEach((item, i) => (item.className = i === layer + 1 ? 'strong ai' : ''));
    const v = d.attn[layer],
      max = Math.max(...v);
    q('.heat').innerHTML = v
      .map(
        (x, i) =>
          '<button type="button" data-token="' +
          i +
          '" aria-pressed="' +
          (i === tokenIndex) +
          '" title="#' +
          i +
          ' · ID ' +
          d.ids[i] +
          ' · ' +
          (100 * x).toFixed(3) +
          '%" style="background:color-mix(in srgb,var(--ai) ' +
          (5 + 45 * Math.sqrt(x / max)) +
          '%,var(--bg));' +
          (max === x ? 'box-shadow:inset 0 0 0 2px var(--ai);font-weight:600' : '') +
          '">' +
          safe(d.tokens[i]).replaceAll(' ', '·') +
          '</button>',
      )
      .join('');
    tokenInfo();
    q('.heat').onclick = (e) => {
      const target = e.target.closest('[data-token]');
      if (!target) return;
      const index = Number(target.dataset.token);
      tokenIndex = tokenIndex === index ? -1 : index;
      q('.heat')
        .querySelectorAll('button')
        .forEach((el, k) => el.setAttribute('aria-pressed', k === tokenIndex));
      tokenInfo();
      if (tokenIndex >= 0) GomokuQKV.focusKey(tokenIndex);
    };
    const top = v
      .map((x, i) => ({ x, i }))
      .sort((a, b) => b.x - a.x)
      .slice(0, 3);
    el('top').textContent =
      T('点选词元可比较各层 · 权重前三　', 'Select a token to compare layers · Top 3 ') +
      top.map(({ x, i }) => '「' + d.tokens[i] + '」' + pct(x)).join('　');
    el('layer')
      .querySelectorAll('button')
      .forEach((b, i) => b.setAttribute('aria-pressed', i === layer));
    GomokuQKV.set({
      getShareLink() {
        save();
        const url = new URL(shareUrl);
        url.hash = 'qkv';
        return url.href;
      },
      d,
      view,
      scene,
      swap,
      layer,
      save,
      changeLayer(i) {
        layer = i;
        attention();
        save();
      },
    });
  }
  const result = (t) => t.opts[t.probs.indexOf(Math.max(...t.probs))];
  function paintTrial() {
    board();
    tree();
    el('try')
      .querySelectorAll('button')
      .forEach((b, i) => b.setAttribute('aria-pressed', preview === i - 1));
    const a = R[preview];
    const msg = [
      T('黑棋已有连续四子，只有 ' + alg + ' 能封住开口。', 'Only ' + alg + ' blocks Black’s four.'),
      T(
        '白棋下 ' + alg + ' 就连成五子，黑棋没有应手机会。',
        'White wins immediately at ' + alg + '.',
      ),
      T(
        '黑棋的斜线中间有空隙。白棋必须堵住 ' + alg + '。',
        'White must block the diagonal gap at ' + alg + '.',
      ),
      T(
        '三个候选同分，按列、行升序选 ' + alg + '。',
        'All three tie. Column, then row order selects ' + alg + '.',
      ),
    ][scene];
    el('meaning').textContent =
      view === 5
        ? T(
            '仅搜索所选三个候选点；未结束的局面用五格窗口评分。',
            'Search compares the three listed options using five-cell window scores.',
          )
        : msg;
    const base = views[0][2 * scene + Number(swap)];
    const mapped = base.opts[pick];
    const deltas = d.probs.map(
      (p, i) =>
        abc[i] +
        ' ' +
        ((p - base.probs[i]) * 100 >= 0 ? '+' : '') +
        ((p - base.probs[i]) * 100).toFixed(1),
    );
    el('comp').textContent =
      view === 3
        ? T('将第 14 层第 3 个注意力头的输出置零。首选 ', 'Layer 14, head 3 zeroed. Pick ') +
          result(base) +
          ' → ' +
          ai +
          T('。概率变化（百分点） ', ' · Change in percentage points ') +
          deltas.join(' / ')
        : view === 1 || view === 2
          ? T(
              '将模型首选映射回原棋盘，变换前后分别为 ',
              'Model picks in original coordinates, before → after transformation: ',
            ) +
            result(base) +
            ' → ' +
            mapped
          : '';
    const original = view === 5 ? liveRows[0] : views[view][2 * scene],
      alt = view === 5 ? liveRows[1] : views[view][2 * scene + 1];
    syncStatus();
    el('verdict').textContent =
      a && a.reply && !reply
        ? T(
            '白棋先走 ' + a.s + '，当前评分 ' + score(a.now) + '。',
            'White plays ' + a.s + '. Score ' + score(a.now) + '.',
          )
        : a
          ? T('① 白 ', '① White ') +
            a.s +
            (a.reply
              ? T('　② 黑 ', '　② Black ') +
                a.reply +
                '　' +
                (a.v === -WIN
                  ? T('黑棋连五，白负。', 'Black wins.')
                  : T('未分胜负，白方评分 ', 'White score ') + score(a.v))
              : T('　白棋直接获胜。', '　White wins.'))
          : T('选项换序前后，模型首选 ', 'Before → after reordering · Model ') +
            result(original) +
            ' → ' +
            result(alt) +
            T('，搜索均选 ', ' · Search stays at ') +
            alg;
    q('.calcs').innerHTML =
      (en ? ['White', 'Score', 'Reply', 'Result'] : ['白棋', '落子后', '黑棋应手', '最终评分'])
        .map((t) => '<span class="small">' + t + '</span>')
        .join('') +
      R.map((a, i) =>
        [abc[i] + ' · ' + a.s, score(a.now), a.reply || '—', score(a.v)]
          .map(
            (t) =>
              '<span class="' +
              (i === preview ? 'picked ' : '') +
              (a.s === alg ? 'strong algo' : '') +
              '">' +
              t +
              '</span>',
          )
          .join(''),
      ).join('');
  }
  function refresh() {
    tokenIndex = -1;
    pause();
    step = 0;
    reply = true;
    d = view === 5 ? liveRows[Number(swap)] : views[view][scene * 2 + Number(swap)];
    R = search(d);
    pick = d.probs.indexOf(Math.max(...d.probs));
    ai = d.opts[pick];
    alg = bestOf(R).s;
    el('scenario').selectedIndex = scene;
    el('swap').checked = swap;
    if (view === 5) el('view').value = 'live';
    else el('view').selectedIndex = view;
    el('scenario').disabled = view === 5;
    controls();
    model();
    attention();
    paintTrial();
  }
  function save() {
    const url = new URL(location.href);
    if (GomokuDeep.active) {
      for (const [id, page] of [
        ['atlasNav', 'atlas'],
        ['to-sweep', 'sweep'],
      ]) {
        const target = GomokuDeep.carry(new URL('./' + page + '.html', location.href));
        target.searchParams.set('swap', Number(swap));
        if (en) target.searchParams.set('lang', 'en');
        document.getElementById(id).href = target.href;
      }
    }
    url.searchParams.set('p', scene + 1);
    url.searchParams.delete('moves');
    url.searchParams.set('view', view >= 4 ? 0 : view);
    url.searchParams.set('swap', Number(swap));
    url.searchParams.set('move', preview);
    url.searchParams.set('layer', layer);
    url.searchParams.set('half', Number(!reply && preview >= 0));
    GomokuQKV.appendParams(url);
    shareUrl =
      location.protocol === 'file:'
        ? 'https://haunted-pickle-orbit.github.io/GomokuLens/' + url.search + url.hash
        : url.href;
    if (location.protocol !== 'file:') history.replaceState(null, '', url);
    url.searchParams.set('lang', en ? 'zh' : 'en');
    document.getElementById('lang').href = url.href;
  }
  const param = (k, min, max, fallback) => {
    const value = Number(params.get(k));
    return params.has(k) && Number.isInteger(value) && value >= min && value <= max
      ? value
      : fallback;
  };
  scene = param('p', 1, 4, 1) - 1;
  view = param('view', 0, 3, 0);
  layer = param('layer', 0, 2, 1);
  preview = param('move', -1, 2, -1);
  swap = !!param('swap', 0, 1, 1);
  el('scenario').onchange = (e) => {
    scene = e.target.selectedIndex;
    preview = -1;
    refresh();
    save();
  };
  el('swap').onchange = (e) => {
    swap = e.target.checked;
    preview = -1;
    refresh();
    save();
  };
  el('view').onchange = (e) => {
    view = e.target.value === 'live' ? 5 : e.target.selectedIndex;
    preview = -1;
    refresh();
    save();
  };
  q('.trace').onclick = (e) => {
    const r = q('.trace').getBoundingClientRect();
    if (e.clientY - r.y > 66)
      showMove(Math.max(0, Math.min(2, Math.floor((3 * (e.clientX - r.x)) / r.width))));
  };
  q('.figure').onclick = (e) => {
    if (e.target.hasAttribute('data-choice')) showMove(Number(e.target.dataset.choice));
  };
  function validate(data) {
    const floats = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
    const prob = (a, n) =>
      floats(a, n) &&
      a.every((v) => v >= 0 && v <= 1) &&
      Math.abs(a.reduce((x, y) => x + y, 0) - 1) < 1e-4;
    const natural = (n) => Number.isSafeInteger(n) && n > 0;
    if (!Array.isArray(data) || data.length !== 8) return false;
    // Only accept the four preset positions under a common board symmetry.
    const compatible = Array.from({ length: 8 }, (_, i) => i).some((i) =>
      data.every((row, index) =>
        ['moves', 'opts'].every(
          (field) =>
            JSON.stringify(row[field]) ===
            JSON.stringify(views[0][index][field].map((p) => transform(p, i % 4, i >= 4))),
        ),
      ),
    );
    return (
      compatible &&
      data.every(
        (t) =>
          Array.isArray(t.tokens) &&
          t.tokens.length > 0 &&
          t.tokens.length <= 512 &&
          t.tokens.every((x) => typeof x === 'string' && x.length < 100) &&
          t.tokens.join('') === t.prompt &&
          floats(t.ids, t.tokens.length) &&
          floats(t.logits, 3) &&
          prob(t.probs, 3) &&
          t.attn.length === 3 &&
          t.attn.every((a) => prob(a, t.tokens.length)) &&
          t.vectors.length === 4 &&
          t.vectors.every((a) => floats(a, 24)) &&
          floats(t.layers || [1, 14, 28], 3) &&
          natural(t.heads ?? 16) &&
          natural(t.dim ?? 1024),
      )
    );
  }
  el('file').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      if (file.size > 2000000) throw Error();
      const data = JSON.parse(await file.text());
      if (!validate(data)) throw Error();
      views[4] = data;
      if (!el('view').querySelector('[value="imported"]'))
        el('view').add(new Option(T('本地实验', 'Imported'), 'imported'), 4);
      view = 4;
      preview = -1;
      refresh();
      save();
      el('msg').textContent = T('已载入 8 条记录。', 'Loaded eight records.');
    } catch {
      el('msg').textContent = T('无法载入，请检查数据格式。', 'Invalid or incompatible dataset.');
    }
  };
  if (GomokuDeep.active) {
    const rows = await GomokuDeep.load('qkv');
    if (!rows) return;
    liveRows = rows.map((row) => row.sample);
    view = 5;
    swap = params.get('swap') === '1';
    el('view').add(new Option(T('本手实验', 'Game position'), 'live'));
  } else report();
  refresh();
  if (GomokuDeep.active && location.hash === '#qkv')
    requestAnimationFrame(() => document.getElementById('qkv').scrollIntoView());
  if (params.get('half') === '1' && preview >= 0 && R[preview].reply) {
    reply = false;
    step = Math.max(
      0,
      trialPath().findIndex((f) => f.i === preview),
    );
    paintTrial();
  }
  save();
  if (!GomokuDeep.active) initLive();
  let size;
  new ResizeObserver(() => {
    const next = root.clientWidth;
    if (next !== size) {
      size = next;
      board();
      tree();
    }
  }).observe(root);
})();
