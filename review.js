'use strict';
// The move record is the authority. Review controls never make a move.
function GomokuReplay({
  el,
  tr,
  en,
  params,
  coords,
  record,
  readProbe,
  restore,
  notify,
  go,
  confirmReport,
  enrich,
}) {
  const text = (k, value) => (el(k).textContent = value);
  const span = (value, cls = '') => {
    const x = document.createElement('span');
    x.textContent = value;
    x.className = cls;
    return x;
  };
  const p = (value) => {
    const x = document.createElement('p');
    x.textContent = value;
    return x;
  };
  const pct = (x) => (x > 0 && x < 0.00005 ? '<0.01%' : (100 * x).toFixed(2) + '%');
  const tag = (k) => 'L' + (1 + Math.floor(k / 16)) + ' H' + ((k % 16) + 1);
  const mark = (values) => values.indexOf(Math.max(...values));
  const pretty = (s) => s.replaceAll(' ', '·').replaceAll('\n', '↵');
  const ui = GomokuTracePanel({ mount: el('traceView'), tr, onInspect: links });
  const tabs = ['overview', 'search', 'qkv', 'heads', 'effect'];
  const requested = params.get('tab');
  let tab = tabs.includes(requested) ? requested : null;
  let state,
    last,
    decoded,
    timer = null,
    loading = false;
  const api = {
    render,
    reset,
    pause,
    confirmReport,
    pair,
    request,
    demo,
    scanning: false,
    tab: () => tab || 'overview',
  };
  if (en) {
    for (const n of document.querySelectorAll('[data-en]')) n.textContent = n.dataset.en;
    el('demoReview').href += '&lang=en';
  }
  for (const [i, name] of ['trackedA', 'trackedB'].entries()) {
    const menu = el(name);
    for (let l = 1; l <= 28; l++) {
      const group = document.createElement('optgroup');
      group.label = 'L' + l;
      for (let h = 0; h < 16; h++) {
        const k = (l - 1) * 16 + h;
        group.append(new Option(tag(k), k));
      }
      menu.append(group);
    }
    menu.value = 210 + i;
  }
  function pair() {
    return [Number(el('trackedA').value), Number(el('trackedB').value)];
  }
  function disableTwin() {
    const current = pair();
    for (const [i, name] of ['trackedA', 'trackedB'].entries()) {
      const menu = el(name),
        prev = menu.querySelector('option:disabled');
      if (prev) prev.disabled = false;
      menu.options[current[1 - i]].disabled = true;
    }
  }
  disableTwin();
  el('trackedA').onchange = el('trackedB').onchange = disableTwin;
  function reset() {
    pause();
    loading = false;
    api.scanning = false;
    text('scanProgress', '');
    last = decoded = null;
    ui.clear();
  }
  async function request(moves, pair, controller, kind) {
    const opts = GomokuLab.shortlist(moves);
    const deadline = setTimeout(() => controller.abort(), 90000);
    try {
      const r = await fetch('/api/probe', {
        method: 'POST',
        mode: 'same-origin',
        redirect: 'error',
        signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ moves, opts, trace: pair }),
      });
      if (!r.ok) throw Error('probe');
      const probe = await r.json();
      const model = readProbe(probe, moves, opts, kind);
      if (!probe.trace) return { model, probe: null };
      record.check(probe, moves, pair);
      return { probe, model };
    } finally {
      clearTimeout(deadline);
    }
  }
  let samplePromise;
  function readSample() {
    if (!samplePromise)
      samplePromise = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = './game-sample.js';
        script.onload = () => resolve(GomokuGameSample);
        script.onerror = () => {
          samplePromise = null;
          reject(Error('sample'));
        };
        document.head.append(script);
      });
    return samplePromise;
  }
  async function demo() {
    loading = true;
    notify(tr('正在读取实测对局…', 'Loading the recorded game…'));
    try {
      const sample = await readSample();
      if (!loading) return;
      const data = record.unpack(sample, true);
      const at = Number(params.get('at'));
      if (params.has('at') && Number.isInteger(at) && at >= 0 && at <= data.history.length)
        data.cursor = at;
      loading = false;
      restore(data, true);
      if (params.get('autoplay') === '1') el('autoReplay').click();
    } catch {
      if (loading)
        notify(tr('实测棋谱加载失败，请重新打开示例。', 'Could not load the recorded game.'), true);
      loading = false;
    }
  }
  function pause() {
    clearInterval(timer);
    timer = null;
    text('autoReplay', tr('▶ 自动复盘', '▶ Replay'));
  }
  function seek(i) {
    pause();
    go(i);
  }
  el('prevWhite').onclick = () => seek(Math.max(0, Math.floor((state.cursor - 1) / 2) * 2));
  el('nextWhite').onclick = () =>
    seek(Math.min(state.history.length, Math.floor(state.cursor / 2) * 2 + 2));
  el('autoReplay').onclick = () => {
    if (timer) {
      pause();
      return;
    }
    if (state.cursor >= state.history.length) go(0);
    const step = () => {
      const next = Math.min(state.history.length, Math.floor(state.cursor / 2) * 2 + 2);
      go(next);
      if (next >= state.history.length) pause();
    };
    timer = setInterval(step, 2800);
    text('autoReplay', tr('Ⅱ 暂停', 'Ⅱ Pause'));
    if (state.cursor === 0) step();
  };
  el('scanHere').onclick = () => enrich(false);
  el('scanAll').onclick = () => enrich(true);
  el('stopScan').onclick = () => el('cancelProbe').click();
  el('saveReview').onclick = () => {
    pause();
    const data = record.pack(state.history, state.reports, state.cursor);
    const a = document.createElement('a');
    if (state.demo) data.sample = true;
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
    a.download = 'gomokulens-' + data.moves.length + '-review.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    notify(
      tr(
        '保存整局棋谱和已记录的模型数据。用「打开复盘」重新载入。',
        'Saved the game and its available model records. Use Open review to reload.',
      ),
    );
  };
  el('openReview').onclick = () => {
    pause();
    el('reviewFile').click();
  };
  el('reviewFile').onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = '';
    try {
      if (file.size > 256 * 1024 * 1024) throw Error('size');
      const before = state.history;
      const raw = JSON.parse(await file.text());
      const result = record.unpack(raw);
      let sample = false;
      if (raw.sample === true && raw.moves.length === 14) {
        // Only offer the bundled experiments for an exact match with the recorded game.
        const source = await readSample().catch(() => null);
        sample =
          !!source &&
          raw.moves.join() === source.moves.join() &&
          raw.turns.every(
            (r, i) =>
              r.playedBy === 'model' &&
              JSON.stringify(r.probe) === JSON.stringify(source.probes[i]),
          );
      }
      if (before !== state.history || state.busy) throw Error('busy');
      restore(result, sample);
      notify(tr('已恢复整局棋谱与记录的分析。', 'Review and recorded data restored.'));
    } catch {
      notify(
        tr(
          '无法打开复盘，请使用有效的 GomokuLens 复盘 JSON（不超过 256 MB）。',
          'Choose a valid GomokuLens review JSON, at most 256 MB.',
        ),
        true,
      );
    }
  };
  for (const b of el('reviewTabs').children)
    b.onclick = () => {
      tab = b.dataset.tab;
      if (state.preview && tab !== 'search') {
        seek(state.cursor);
        return;
      }
      show();
    };
  function timeline() {
    const { history, reports, cursor, busy } = state;
    const box = el('reviewChart');
    box.replaceChildren();
    const count = Math.floor(history.length / 2);
    const rows = Array.from({ length: count }, (_, i) => reports[2 * i + 1]);
    const measured = rows.some((r) => r?.model);
    const maxNodes = Math.max(1, ...rows.map((r) => r?.nodes || 0));
    let differences = 0,
      total = 0;
    rows.forEach((r, i) => {
      const n = 2 * i + 2,
        move = coords(history[n - 1]),
        model = r?.model;
      const value = measured
        ? model
          ? model.probs[model.best]
          : null
        : r?.nodes
          ? r.nodes / maxNodes
          : null;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.dataset.ply = n;
      const different = model && r?.list && r.list[0].i !== model.i;
      if (model && r?.list) {
        total++;
        if (different) differences++;
      }
      btn.classList.toggle('different', !!different);
      btn.classList.toggle('missing', value === null);
      btn.setAttribute('aria-pressed', n === cursor);
      btn.style.setProperty('--value', (value || 0) * 100 + '%');
      btn.append(
        span(
          value === null
            ? '—'
            : measured
              ? Math.round(100 * value) + '%'
              : r.nodes.toLocaleString(),
          'rv-number',
        ),
        span('', 'rv-column'),
        span(n + ' · ' + move),
      );
      btn.title =
        tr('第 ' + n + ' 手 ', 'Move ' + n + ' ') +
        move +
        (model ? ' · Qwen ' + coords(model.i) + ' ' + pct(model.probs[model.best]) : '') +
        (r?.list ? ' · Minimax ' + coords(r.list[0].i) : '');
      btn.setAttribute('aria-label', btn.title);
      btn.disabled = busy;
      btn.onclick = () => seek(n);
      box.append(btn);
    });
    const active = box.querySelector('[aria-pressed=true]');
    if (active && box.scrollWidth > box.clientWidth)
      box.scrollLeft =
        active.offsetLeft - box.offsetLeft - box.clientWidth / 2 + active.offsetWidth / 2;
    text(
      'trackTitle',
      measured ? tr('Qwen 首选概率', 'Qwen top probability') : tr('搜索节点数', 'Search nodes'),
    );
    text(
      'trackHint',
      !count
        ? tr(
            '白棋每次落子后，点选轨迹或拖动进度条复盘。',
            'Click a turn or drag the slider after White plays.',
          )
        : measured
          ? tr(
              '每列对应一次白棋应手。紫色表示与搜索分歧（' +
                differences +
                ' / ' +
                total +
                '）。横线表示未记录。',
              'One bar per White turn. Purple marks disagreement with search (' +
                differences +
                ' / ' +
                total +
                '). A dash means no reading.',
            )
          : tr(
              '柱高为搜索节点数。点选一手回看，横线表示尚未计算。',
              'Bar height shows node count. Click a turn to revisit it. A dash means no search yet.',
            ),
    );
    el('autoReplay').disabled = busy || !count;
    el('prevWhite').disabled = busy || cursor < 2;
    el('nextWhite').disabled = busy || cursor >= history.length;
    el('openReview').disabled = busy;
    el('saveReview').disabled = busy || !history.length;
  }
  function comparePicks(rep, played) {
    const labels = [tr('实际落子', 'Played'), 'Qwen', 'Minimax'];
    const picks = [played, rep?.model?.i, rep?.list?.[0].i];
    el('reviewPicks').replaceChildren(
      ...picks.map((m, i) => {
        const value = Number.isInteger(m) ? coords(m) : '—';
        const group = document.createElement('div');
        const strong = document.createElement('b');
        strong.textContent = value;
        group.append(span(labels[i]), strong);
        return group;
      }),
    );
  }
  function overview(rep) {
    const box = el('reviewOverview');
    box.replaceChildren();
    const model = rep?.model;
    if (!model) return;
    const title = document.createElement('h3');
    title.textContent = tr('候选落点 · 三选一', 'Three-move model readout');
    box.append(title);
    model.opts.forEach((s, c) => {
      const row = document.createElement('div');
      row.className = 'rv-prob' + (c === model.best ? ' best' : '');
      row.style.setProperty('--value', 100 * model.probs[c] + '%');
      row.append(span('ABC'[c] + '　' + s), span('', 'rv-band'), span(pct(model.probs[c])));
      box.append(row);
    });
    box.append(
      p(
        tr(
          'Qwen 只在这三点中选，Minimax 每层最多搜 12 点。概率不代表胜率。',
          'Qwen chooses among three points. Search uses up to 12 per ply. Scores are not win rates.',
        ),
      ),
    );
    const probe = rep.probe;
    if (!probe) return;
    const heading = document.createElement('h3');
    heading.textContent = tr('末词关注位置 · 各层全头平均', 'Last query · mean attention by layer');
    box.append(heading);
    probe.attn.forEach((row, l) => {
      const top = row
        .map((v, i) => i)
        .sort((a, b) => row[b] - row[a])
        .slice(0, 3);
      const line = document.createElement('div');
      line.className = 'rv-top';
      line.append(span('L' + probe.layers[l]));
      for (const j of top) {
        const chip = span(pretty(probe.tokens[j]) + ' ' + (100 * row[j]).toFixed(1) + '%');
        chip.title = '#' + j + ' · ' + pct(row[j]);
        line.append(chip);
      }
      box.append(line);
    });
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    summary.textContent = tr('原始提示词与分数', 'Prompt and logits');
    details.append(
      summary,
      p(probe.prompt),
      p('logits　' + probe.logits.map((x) => x.toFixed(4)).join(' / ')),
    );
    box.append(details);
  }
  function interventions(probe, trace) {
    const box = el('reviewEffect');
    box.replaceChildren();
    const labels = [
      tr('原模型', 'Original'),
      ...trace.pair.map((k) => tr('关 ', 'Off ') + tag(k)),
      tr('同时关', 'Both off'),
    ];
    const header = document.createElement('div');
    header.className = 'rv-exp head';
    header.append(
      span(tr('条件', 'Trial')),
      ...probe.opts.map((x) => span(x)),
      span(tr('首选', 'Pick')),
    );
    box.append(header);
    [probe.probs, ...trace.probs].forEach((probs, i) => {
      const row = document.createElement('div');
      row.className = 'rv-exp';
      const best = mark(probs);
      row.append(
        span(labels[i]),
        ...probs.map((v, c) => span(pct(v), c === best ? 'strong' : '')),
        span(probe.opts[best], 'strong'),
      );
      box.append(row);
    });
    const a = probe.opts[mark(probe.probs)],
      b = probe.opts[mark(trace.probs[2])];
    const summary = p(
      (a === b
        ? tr('同时关闭后仍选 ', 'Both off, same move ') + a
        : tr('同时关闭后改选 ', 'Both off ') + a + ' → ' + b) +
        tr(
          '。每行都是同一局面下独立计算的结果，不会改动棋谱。',
          '. Each row is measured separately. The record stays unchanged.',
        ),
    );
    summary.className = 'rv-explain';
    box.append(
      summary,
      p(
        tr(
          '在输出投影前，将指定头在所有位置的输出置零，再算完后续层。',
          'The selected heads are zeroed at every position just before output projection. The remaining layers run normally.',
        ),
      ),
    );
  }
  function links() {
    const { cursor, history, localKind, demo, busy } = state;
    const allowed =
      cursor >= 2 && cursor % 2 === 0 && cursor <= 222 && (demo || localKind) && !busy;
    el('reviewDetails').hidden = !allowed;
    if (!allowed) return;
    // Carry the inspected cell to each lab that actually measures it.
    const cell = ui.selection();
    const qkv = {},
      sweep = { head: 3, keep: 100 },
      atlas = {};
    const pairs = { pair: 1, layer: 14, head: 3, layer2: 14, head2: 4 };
    if (cell) {
      const { token, layer, head, dim } = cell;
      Object.assign(atlas, { token, layer, head, mode: 'token' });
      pairs.token = token;
      qkv.kj = token;
      const layerIndex = [1, 14, 28].indexOf(layer);
      if (layerIndex !== -1 && (head === 3 || head === 4)) {
        Object.assign(qkv, { layer: layerIndex, head, dim });
        if (layer === 14) Object.assign(sweep, { head, dim });
      }
    }
    if (decoded) {
      const [a, b] = decoded.pair;
      Object.assign(pairs, {
        layer: Math.floor(a / 16) + 1,
        head: 1 + (a % 16),
        layer2: Math.floor(b / 16) + 1,
        head2: 1 + (b % 16),
      });
    }
    for (const [id, page, extra] of [
      ['fullQkv', 'index', qkv],
      ['fullSweep', 'sweep', sweep],
      ['fullAtlas', 'atlas', atlas],
      ['fullPairs', 'atlas', pairs],
    ]) {
      const url = new URL('./' + page + '.html', location.href);
      url.searchParams.set(
        demo ? 'game' : 'position',
        demo
          ? cursor
          : history
              .slice(0, cursor - 1)
              .map(coords)
              .join(','),
      );
      url.searchParams.set('swap', 0);
      if (en) url.searchParams.set('lang', 'en');
      for (const [key, value] of Object.entries(extra)) url.searchParams.set(key, value);
      if (id === 'fullQkv') url.hash = 'qkv';
      el(id).href = url.href;
    }
    text(
      'deepHint',
      demo
        ? tr(
            '两种候选顺序均已实测。实验页搜索限三个候选、两手推演。',
            'Both orders are recorded. Lab search uses three candidates and two plies.',
          )
        : tr(
            '在新标签页计算两种顺序。实验页搜索限三个候选、两手推演。全头扫描较慢，建议暂停对弈。',
            'Each lab runs both orders locally with a three-candidate, two-ply search. Pause play before a full scan.',
          ),
    );
  }
  function show() {
    const { history, cursor, report, busy, preview, demo, localKind } = state;
    const probe = report?.probe,
      model = report?.model;
    if (last !== probe) {
      last = probe;
      decoded = probe ? GomokuReviewMath.decode(probe, probe.moves, probe.opts) : null;
    }
    const active = preview
      ? 'search'
      : tab || (model || (!cursor && localKind) ? 'overview' : 'search');
    if (demo)
      el('language').href =
        './play.html?game=1&at=' + cursor + '&tab=' + active + (en ? '' : '&lang=en');
    text('reviewTitle', tr('白棋决策', 'White’s decision'));
    text(
      'reviewAt',
      cursor
        ? tr('第 ' + cursor + ' 手', 'Move ' + cursor) + (report ? ' · d=' + report.depth : '')
        : '',
    );
    comparePicks(report, cursor > 0 && cursor % 2 === 0 ? history[cursor - 1] : null);
    for (const b of el('reviewTabs').children)
      b.setAttribute('aria-pressed', active === b.dataset.tab);
    const needsTrace = ['heads', 'qkv', 'effect'].includes(active);
    const needData = (needsTrace && !probe) || (active === 'overview' && !model);
    el('reviewSearch').hidden = active !== 'search';
    el('reviewOverview').hidden = active !== 'overview' || !model;
    el('reviewEffect').hidden = active !== 'effect' || !probe;
    el('traceView').hidden = !probe || !['qkv', 'heads'].includes(active);
    let message = '';
    if (busy)
      message = api.scanning
        ? tr('正在补算，保留实战落子。', 'Recomputing without changing played moves.')
        : tr('正在计算白棋应手…', 'Computing White’s move…');
    else if (cursor % 2)
      message =
        cursor === history.length && outcome(history)
          ? tr(
              '黑棋已结束对局，回到上次应手可看白棋的分析。',
              'Black ended the game. Step back for White’s last decision.',
            )
          : tr(
              '当前是黑棋落子后。前进至白棋应手即可查看结果。',
              'This is Black’s move. Advance to a White move to inspect it.',
            );
    else if (!cursor)
      message = tr(
        '执黑落子开始。每次白棋应手都可从进度条回看。',
        'Play Black to begin. Revisit any White move on the timeline.',
      );
    else if (needData)
      message = localKind
        ? tr(
            '本手尚无完整模型记录，点击「补算本手」可保留落子并分析。',
            'Use Compute this turn to analyze without changing the move.',
          )
        : tr(
            '本手没有模型记录。可以打开保存的复盘，也可以查看实测示例。',
            'No model record for this move. Load a review or open the sample.',
          );
    else if (model && report.playedBy !== 'model')
      message = tr(
        '模型数据来自补算，实战落子按原棋谱显示。',
        'Model scores were recomputed. Played moves follow the record.',
      );
    else if (preview)
      message = tr(
        '虚线为模拟路线，表中为原局面决策。',
        'Dashed stones preview a search line. The table refers to the original position.',
      );
    el('reviewStatus').replaceChildren();
    if (message) el('reviewStatus').append(p(message));
    if (!demo && !localKind && (needData || !cursor || (!model && !busy))) {
      const hint = p(
        tr(
          '公开页可实时看搜索。要看自己这局的 QKV，请在本机打开 ',
          'Search runs in this page. For your own QKV, start ',
        ),
      );
      const a = document.createElement('a');
      a.href = 'https://github.com/haunted-pickle-orbit/GomokuLens/blob/main/experiments/LIVE.md';
      a.textContent = 'start-local.cmd ↗';
      a.target = '_blank';
      a.rel = 'noopener';
      hint.append(a);
      const sample = el('demoReview').cloneNode(true);
      sample.removeAttribute('id');
      hint.append(' · ', sample);
      el('reviewStatus').append(hint);
    }
    if (!el('reviewOverview').hidden) overview(report);
    if (!el('traceView').hidden) ui.render(probe, decoded, active);
    if (!el('reviewEffect').hidden) interventions(probe, decoded);
    links();
    el('liveExtras').hidden = !localKind || demo;
    el('scanHere').disabled = busy || !!preview || cursor < 2 || cursor > 222 || cursor % 2 !== 0;
    el('scanAll').disabled = busy || !!preview || history.length < 2;
    for (const id of ['trackedA', 'trackedB']) el(id).disabled = busy;
    el('stopScan').hidden = !api.scanning;
  }
  function render(next) {
    state = next;
    if (next.busy || next.preview || next.history.length) loading = false;
    show();
    timeline();
  }
  return api;
}
