// One last-query trace per white move. Head IDs are layer-major and zero-based.
function GomokuTracePanel(options) {
  'use strict';
  const { mount, tr } = options;
  const read = (...args) => GomokuReviewMath.read(...args);
  const root = document.createElement('div');
  root.className = 'trace-panel';
  const get = (key) => root.querySelector('[data-tp="' + key + '"]');
  const put = (key, text) => {
    get(key).textContent = text;
  };
  const pct = (x) => (x > 0 && x < 0.0001 ? '<0.01%' : (x * 100).toFixed(2) + '%');
  const fmt = (x) => (x === 0 ? '0' : Math.abs(x) < 0.0001 ? x.toExponential(2) : x.toFixed(4));
  const sign = (x) => (x > 0 ? '+' : '');
  const pp = (x) => sign(x) + (x * 100).toFixed(2) + tr(' 个百分点', ' pp');
  const clean = (s) => s.replaceAll(' ', '·').replaceAll('\n', '↵');
  const vectorNames = [
    ['Q', 'q'],
    ['K', 'k'],
    ['V', 'v'],
    ['O', 'output'],
  ];
  const tag = (k, t = trace) => 'L' + (Math.floor(k / t.heads) + 1) + ' · H' + ((k % t.heads) + 1);
  let trace,
    data,
    tab,
    pinned,
    selected,
    mapHead,
    pairHead,
    selectedKey,
    position,
    dim = 0,
    showDelta = false;
  let values,
    previous,
    weights,
    reference,
    grid = [],
    gridShape;
  root.innerHTML = `
    <div class="tp-row"><b data-tp="query"></b><button data-tp="pin" type="button"></button></div>
    <div class="tp-row">
      <label class="tp-token">K / V<select data-tp="token"></select></label>
      <button type="button" data-tp="top">${tr('最大权重', 'Top key')}</button>
    </div>
    <div data-tp="context" class="tp-snippet" lang="zh-CN"></div>
    <div data-tp="qkv">
      <div class="tp-row tp-switch"><button data-tp="first" type="button"></button><button data-tp="second" type="button"></button></div>
      <label class="tp-row">${tr('维度', 'Index')}<input data-tp="slider" type="range" min="0"><output data-tp="index"></output></label>
      <div data-tp="vectors">
        ${vectorNames.map(([name]) => `<div class="tp-vector"><b>${name}</b><canvas width="1024" height="80" aria-hidden="true" data-tp="bar${name}"></canvas><output data-tp="num${name}"></output><span class="tp-diff" data-tp="diff${name}"></span></div>`).join('')}
      </div>
      <div class="tp-row tp-note"><span>${tr('点色条选维度 · 各行独立缩放', 'Pick a component · per-row scale')}</span><span>− <i class="tp-ramp"></i> +</span></div>
      <div data-tp="formula" class="tp-formula"></div>
      <details><summary>${tr('查看选中维度的计算', 'Inspect selected component')}</summary>
        <div data-tp="detail" class="tp-details"></div>
        <p>${tr('把所有维度的 Q × K 加起来得到点积。归一化前各分数先减去行最大值。末词能看到整行，所有 w × V 的和得到头输出 O。', 'Sum the products to get the dot product. Subtract the row maximum before softmax. The final query sees all keys. Add their weighted values for O.')}</p>
        <div data-tp="softmax" class="tp-details"></div>
      </details>
    </div>
    <div data-tp="heads">
      <div class="tp-row">
        <label>${tr('层', 'Layer')}<select data-tp="layer"></select></label>
        <label>${tr('头', 'Head')}<select data-tp="head"></select></label>
        <button type="button" data-tp="peak"></button>
      </div>
      <div class="tp-row tp-note">
        <span>${tr('层 ↓　头 →', 'Layers ↓　Heads →')}</span>
        <button type="button" data-tp="mode">${tr('显示变化', 'Show change')}</button>
        <span data-tp="scale"></span>
      </div>
      <div data-tp="map" class="tp-map"></div>
      <div data-tp="hover" class="tp-hover"></div>
    </div>
    <div class="tp-row tp-weight" aria-live="polite"><b data-tp="current"></b><span data-tp="change"></span></div>
    <div data-tp="warning" class="tp-warning"></div>
    <div class="tp-note">${tr('当前头权重最高的词元', 'Highest-weight keys in this head')}</div>
    <div data-tp="rank" class="tp-rank"></div>
  `;
  mount.replaceChildren(root);
  const keyName = (j) => '#' + j + ' ' + clean(data.tokens[j]);
  const number = () => data.moves.length + 1;
  const buttonState = (key, pressed) => get(key).setAttribute('aria-pressed', pressed);
  // The fixed instruction and answer suffix move as the board history grows.
  // Align an exact text offset there, not an arbitrary occurrence of the same punctuation.
  function anchor(j) {
    const start = data.tokens.slice(0, j).join('').length;
    for (const text of ['。现在轮到白棋。请选择最佳落点，只回答一个字母。', '。答案：']) {
      const at = data.prompt.indexOf(text);
      if (at >= 0 && start >= at && start + data.tokens[j].length <= at + text.length)
        return { j, text, offset: start - at };
    }
    return { j };
  }
  function locate(source) {
    const { j, text, offset } = selectedKey;
    if (!text) return j;
    const at = source.prompt.indexOf(text);
    if (at < 0) return -1;
    let start = 0;
    for (let k = 0; k < source.tokens.length; k++) {
      if (start === at + offset) return k;
      start += source.tokens[k].length;
    }
    return -1;
  }
  const keyIndex = () => (position < 0 ? trace.n - 1 : Math.min(position, trace.n - 1));
  const currentValue = (k) => trace.attention[k * trace.n + keyIndex()];
  const previousValue = (k) => pinned.trace.attention[k * pinned.trace.n + reference];
  const shown = (k) =>
    showDelta && comparable() ? currentValue(k) - previousValue(k) : currentValue(k);
  function comparable() {
    return (
      pinned &&
      position >= 0 &&
      position < trace.n &&
      pinned.data.modelType === data.modelType &&
      pinned.trace.layers === trace.layers &&
      pinned.trace.heads === trace.heads &&
      reference >= 0 &&
      reference < pinned.trace.n &&
      data.ids[position] === pinned.data.ids[reference]
    );
  }
  function selectKey(j) {
    selectedKey = anchor(j);
    update();
  }
  function selectHead(k) {
    selected = k;
    if (tab === 'heads') mapHead = k;
    if (trace.pair.includes(k)) pairHead = k;
    update();
  }
  function tokenInfo() {
    const j = keyIndex(),
      n = trace.n;
    get('token').value = j;
    put('query', tr('末词', 'Query') + ' ' + keyName(n - 1));
    const mark = document.createElement('mark');
    mark.textContent = clean(data.tokens[j]);
    get('context').replaceChildren(
      (j > 6 ? '…' : '') + data.tokens.slice(Math.max(0, j - 6), j).join(''),
      mark,
      data.tokens.slice(j + 1, j + 7).join('') + (j + 7 < n ? '…' : ''),
    );
    put(
      'pin',
      pinned
        ? tr('取消固定第 ' + pinned.move + ' 手', 'Unpin move ' + pinned.move)
        : tr('固定本手', 'Pin move'),
    );
    buttonState('pin', !!pinned);
    const ok = comparable();
    put('current', tag(selected) + '　' + pct(currentValue(selected)));
    put('change', !ok ? '' : 'Δ ' + pp(currentValue(selected) - previousValue(selected)));
    let warning = '';
    if (j !== position)
      warning = tr(
        '此步没有选定位置，暂看末词。',
        'Key outside this prompt. Showing the last token.',
      );
    else if (pinned && !ok)
      warning = tr(
        '同一编号的词元或模型结构不同，已隐藏差值。',
        'Token at this index or model layout differs. Changes hidden.',
      );
    else if (ok) {
      const aligned = reference === j ? '' : '#' + reference + ' → #' + j + ' · ';
      warning =
        aligned +
        tr(
          'Δ 为本手减去固定手，注意力差以百分点计。',
          'Δ = current minus pinned. Attention uses percentage points.',
        );
    }
    put('warning', warning);
    get('warning').hidden = !warning;
  }
  function rank() {
    const order = Array.from(weights.keys())
      .sort((x, y) => weights[y] - weights[x])
      .slice(0, 3);
    const buttons = order.map((j) => {
      const b = document.createElement('button'),
        label = document.createElement('span');
      b.type = 'button';
      label.textContent = keyName(j);
      b.append(label, pct(weights[j]));
      b.setAttribute('aria-pressed', j === keyIndex());
      b.onclick = () => {
        selectKey(j);
        get('rank').querySelector('[aria-pressed=true]')?.focus({ preventScroll: true });
      };
      return b;
    });
    get('rank').replaceChildren(...buttons);
  }
  function drawVector(canvas, vec, d) {
    const ctx = canvas.getContext('2d'),
      w = canvas.width,
      h = canvas.height,
      step = w / vec.length;
    const max = Math.max(...vec.map(Math.abs)) || 1;
    ctx.fillStyle = '#f5f4f2';
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < vec.length; i++) {
      ctx.fillStyle = vec[i] < 0 ? '#c55821' : '#603ab8';
      ctx.globalAlpha = Math.sqrt(Math.abs(vec[i]) / max);
      ctx.fillRect(i * step, 0, step * 0.93, h);
    }
    ctx.globalAlpha = 1;
    const line = Math.max(10, step),
      x = Math.min(w - line, Math.max(0, (d + 0.5) * step - line / 2));
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 9;
    ctx.strokeRect(x, 4, line, h - 8);
    ctx.strokeStyle = '#152e2c';
    ctx.lineWidth = 5;
    ctx.strokeRect(x, 4, line, h - 8);
  }
  function components() {
    const d = Math.min(dim, trace.width - 1);
    get('slider').value = d;
    options.onInspect?.();
    put('index', d + ' / ' + (trace.width - 1));
    get('vectors').classList.toggle('tp-compare', !!previous);
    for (const [name, key] of vectorNames) {
      const v = values[key],
        delta = previous ? v[d] - previous[key][d] : 0;
      drawVector(get('bar' + name), v, d);
      put('num' + name, fmt(v[d]));
      put('diff' + name, previous ? sign(delta) + fmt(delta) : '');
      get('diff' + name).hidden = !previous;
    }
    const c = '[' + d + ']';
    put(
      'detail',
      'Q' +
        c +
        ' × K' +
        c +
        ' ≈ ' +
        fmt(values.products[d]) +
        '\nw × V' +
        c +
        ' ≈ ' +
        fmt(values.contribution[d]) +
        '\nO' +
        c +
        ' ≈ ' +
        fmt(values.contribution[d]) +
        ' + (' +
        fmt(values.output[d] - values.contribution[d]) +
        ') ≈ ' +
        fmt(values.output[d]),
    );
  }
  function explainSoftmax(which) {
    const { q, k } = trace.rows[which];
    const scores = new Float64Array(trace.n);
    for (let j = 0; j < trace.n; j++) {
      let dot = 0;
      for (let t = 0; t < trace.width; t++) dot += q[t] * k[j * trace.width + t];
      scores[j] = dot / Math.sqrt(trace.width);
    }
    const max = Math.max(...scores);
    const sum = scores.reduce((total, x) => total + Math.exp(x - max), 0);
    put(
      'softmax',
      'w ≈ exp(' + fmt(values.score - max) + ') / ' + fmt(sum) + ' ≈ ' + fmt(values.weight),
    );
  }
  function vectors() {
    const which = trace.pair.indexOf(selected);
    const peer = comparable() ? pinned.trace.pair.indexOf(selected) : -1;
    values = read(trace, which, keyIndex());
    previous =
      peer >= 0 && pinned.trace.width === trace.width ? read(pinned.trace, peer, reference) : null;
    for (const [idx, key] of ['first', 'second'].entries()) {
      put(key, tag(trace.pair[idx]));
      buttonState(key, which === idx);
    }
    get('slider').max = trace.width - 1;
    components();
    explainSoftmax(which);
    put(
      'formula',
      'Q · K ≈ ' +
        fmt(values.dot) +
        '\n(Q · K) / √' +
        trace.width +
        ' ≈ ' +
        fmt(values.score) +
        '\nSoftmax → w ≈ ' +
        pct(values.weight),
    );
    if (!previous && comparable())
      put(
        'warning',
        tr(
          '固定手未记录此头的向量，只比较注意力。',
          'No matching vectors in pinned move. Comparing attention only.',
        ),
      );
  }
  function buildGrid() {
    const { heads, layers } = trace,
      shape = layers + 'x' + heads;
    if (shape === gridShape) return;
    gridShape = shape;
    grid = [];
    for (const [name, size] of [
      ['layer', layers],
      ['head', heads],
    ]) {
      get(name).replaceChildren(...Array.from({ length: size }, (_, k) => new Option(k + 1, k)));
    }
    const box = get('map');
    box.style.gridTemplateColumns = '20px repeat(' + heads + ', minmax(0,1fr))';
    const label = (x) => {
      const b = document.createElement('span');
      b.textContent = x;
      return b;
    };
    const nodes = [label('')];
    for (let h = 1; h <= heads; h++) nodes.push(label(h === 1 || h % 2 === 0 ? h : ''));
    for (let layer = 0; layer < layers; layer++) {
      nodes.push(
        label(layer === 0 || layer === layers - 1 || (layer + 1) % 4 === 0 ? layer + 1 : ''),
      );
      for (let h = 0; h < heads; h++) {
        const b = document.createElement('button');
        b.type = 'button';
        b.dataset.head = grid.length;
        grid.push(b);
        nodes.push(b);
      }
    }
    box.replaceChildren(...nodes);
  }
  function headName(k) {
    return (
      tag(k) +
      '　' +
      pct(currentValue(k)) +
      (comparable() ? '　Δ ' + pp(currentValue(k) - previousValue(k)) : '')
    );
  }
  function heatmap() {
    buildGrid();
    options.onInspect?.();
    const diff = showDelta && comparable();
    get('layer').value = Math.floor(selected / trace.heads);
    get('head').value = selected % trace.heads;
    get('mode').hidden = !comparable();
    buttonState('mode', !!diff);
    put('peak', diff ? tr('最大变化', 'Max change') : tr('最大权重', 'Max weight'));
    const ramp = document.createElement('i');
    ramp.className = 'tp-ramp' + (diff ? '' : ' tp-positive');
    get('scale').replaceChildren(
      diff ? '−100 ' : '0 ',
      ramp,
      diff ? ' +100 ' + tr('百分点', 'pp') : ' 100%',
    );
    for (const [k, el] of grid.entries()) {
      const v = shown(k);
      const color = diff ? (v < 0 ? '#c55821' : '#603ab8') : '#006657';
      el.style.background =
        'color-mix(in srgb,' +
        color +
        ' ' +
        100 * Math.sqrt(Math.abs(v)) +
        '%, ' +
        (diff ? '#f5f1f9' : '#e5f3ee') +
        ')';
      el.tabIndex = k === selected ? 0 : -1;
      el.setAttribute('aria-pressed', k === selected);
      el.setAttribute('aria-label', headName(k));
    }
    put(
      'hover',
      tr(
        '点选格子或用方向键查看各头。颜色按绝对值的平方根缩放。',
        'Click or use arrow keys. Color uses square-root magnitude.',
      ),
    );
  }
  function update() {
    const offset = selected * trace.n;
    weights = trace.attention.subarray(offset, offset + trace.n);
    if (selectedKey == null) selectedKey = anchor(weights.indexOf(Math.max(...weights)));
    position = locate(data);
    reference = pinned ? locate(pinned.data) : -1;
    tokenInfo();
    if (tab === 'heads') heatmap();
    else vectors();
    rank();
  }
  function render(next, nextTrace, mode) {
    const refresh = data !== next || trace !== nextTrace;
    data = next;
    trace = nextTrace;
    if (mode !== tab) selected = mode === 'qkv' ? (pairHead ?? selected) : (mapHead ?? selected);
    tab = mode;
    if (refresh)
      get('token').replaceChildren(...data.tokens.map((_, j) => new Option(keyName(j), j)));
    if (
      selected == null ||
      selected >= trace.layers * trace.heads ||
      (tab === 'qkv' && !trace.pair.includes(selected))
    )
      selected = trace.pair[0];
    get('qkv').hidden = tab !== 'qkv';
    get('heads').hidden = tab !== 'heads';
    root.hidden = false;
    update();
  }
  function clear() {
    root.hidden = true;
    data = trace = pinned = selected = selectedKey = weights = values = previous = undefined;
    tab = mapHead = pairHead = undefined;
    dim = 0;
    showDelta = false;
    get('token').replaceChildren();
  }
  get('pin').onclick = () => {
    pinned = pinned ? null : { data, trace, move: number() };
    showDelta = false;
    update();
  };
  get('token').onchange = (e) => selectKey(Number(e.target.value));
  get('top').onclick = () => selectKey(weights.indexOf(Math.max(...weights)));
  get('first').onclick = () => selectHead(trace.pair[0]);
  get('second').onclick = () => selectHead(trace.pair[1]);
  get('slider').oninput = (e) => {
    dim = Number(e.target.value);
    components();
  };
  for (const [name] of vectorNames) {
    get('bar' + name).onclick = (e) => {
      const rect = e.currentTarget.getBoundingClientRect();
      dim = Math.max(
        0,
        Math.min(trace.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * trace.width)),
      );
      components();
    };
  }
  get('map').onclick = (e) => {
    const b = e.target.closest('button');
    if (b) selectHead(Number(b.dataset.head));
  };
  get('map').onpointermove = (e) => {
    const b = e.target.closest('button');
    if (b) put('hover', b.getAttribute('aria-label'));
  };
  get('map').onpointerleave = () => {
    if (trace) put('hover', headName(selected));
  };
  get('map').onkeydown = (e) => {
    const dir = { ArrowUp: -trace.heads, ArrowDown: trace.heads, ArrowLeft: -1, ArrowRight: 1 }[
      e.key
    ];
    if (!dir) return;
    e.preventDefault();
    const next = selected + dir;
    if (next >= 0 && next < grid.length) {
      selectHead(next);
      grid[selected].focus({ preventScroll: true });
    }
  };
  const chooseHead = () =>
    selectHead(Number(get('layer').value) * trace.heads + Number(get('head').value));
  get('layer').onchange = get('head').onchange = chooseHead;
  get('mode').onclick = () => {
    showDelta = !showDelta;
    heatmap();
  };
  get('peak').onclick = () => {
    let k = 0;
    for (let h = 1; h < grid.length; h++) if (Math.abs(shown(h)) > Math.abs(shown(k))) k = h;
    selectHead(k);
  };
  clear();
  function selection() {
    if (!trace || root.hidden || mount.hidden) return null;
    return {
      token: keyIndex(),
      layer: 1 + Math.floor(selected / trace.heads),
      head: 1 + (selected % trace.heads),
      dim: Math.min(dim, trace.width - 1),
    };
  }
  return { render, clear, selection };
}
