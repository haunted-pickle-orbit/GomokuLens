// Link a single head's attention matrix to the arithmetic inside one cell.
const GomokuQKV = (() => {
  'use strict';
  const root = document.getElementById('qkv');
  const params = new URLSearchParams(location.search);
  const T = (zh, en) => (params.get('lang') === 'en' ? en : zh);
  const id = (name) => document.getElementById('qk-' + name);
  const put = (name, text) => {
    id(name).textContent = text;
  };
  const fmt = (x) => (x === 0 ? '0' : Math.abs(x) < 0.0001 ? x.toExponential(2) : x.toFixed(5));
  const percent = (w) => (w > 0 && w < 0.0001 ? '<0.01%' : (100 * w).toFixed(2) + '%');
  const token = (j) =>
    '#' + j + '  ' + state.d.tokens[j].replaceAll(' ', '·').replaceAll('\n', '↵');
  const vector = (name, zh, en) => `<div class="qk-vector">
    <b class="qk-${name}">${name}</b><span>${T(zh, en)}</span>
    <canvas id="qk-${name}" width="1536" height="66" aria-hidden="true"></canvas>
    <output id="qk-${name}-val"></output></div>`;
  root.innerHTML = `
  <div class="duo">
    <h2 id="qk-heading">${T('QKV · 一个词元如何读取上下文？', 'QKV · How does one token read its context?')}</h2>
    <div class="qk-flex">
      <div class="qk-switch" id="qk-layers"></div>
      <div class="qk-switch" id="qk-heads"><button>H3</button><button>H4</button></div>
      <button id="qk-pair" aria-controls="qk-comparison">${T('双头对比', 'Compare heads')}</button>
    </div>
  </div>
  <p id="qk-status" role="status"></p>
  <div id="qk-body" hidden>
    <div class="qk-controls">
      <label><b class="qk-Q">Q</b>${T('查询位置', 'Query')}<select id="qk-i"></select></label>
      <label><b class="qk-K">K</b> / <b class="qk-V">V</b>${T('读取位置', 'Source')}<select id="qk-j"></select></label>
      <button id="qk-best">${T('看最大权重', 'Top weight')}</button>
      <button id="qk-mask">${T('试试未来位置', 'Try a future key')}</button>
      <button id="qk-end">${T('回到末词', 'Last query')}</button>
    </div>
    <div class="qk-context">
      <span><b class="qk-Q">Q</b> <span id="qk-query-text" lang="zh-CN"></span></span>
      <span><b class="qk-K">K / V</b> <span id="qk-key-text" lang="zh-CN"></span></span>
      <span id="qk-instruction">${T('点矩阵选词元，行选 Q，列选 K 和 V', 'Click the map to select a query row and a key column')}</span>
    </div>
    <div id="qk-comparison" hidden></div>
    <div class="qk-layout" id="qk-single">
      <div class="qk-map">
        <div class="duo"><strong>${T('单头注意力矩阵', 'Attention map')}</strong><span id="qk-shape"></span></div>
        <div class="qk-axes">
          <span id="qk-col"></span><span id="qk-row"></span>
          <canvas id="qk-map" tabindex="0" role="application" aria-label="${T('方向键移动，行选 Q，列选 K 和 V', 'Arrow keys select query rows and source columns')}"></canvas>
        </div>
        <div class="duo qk-scale"><span>0 <i></i> 1</span><span>▧ ${T('未来位置，已遮罩', 'Future keys masked')}</span></div>
        <div id="qk-hint"></div>
        <b>${T('当前行 · 权重最高的词元', 'Top keys in this row')}</b>
        <div id="qk-rank"></div>
      </div>
      <div class="qk-work">
        <div class="duo"><strong><em>01</em> ${T('Q 要找什么，K 能否匹配？', 'Match a query to a key')}</strong>
          <label class="qk-dim">${T('维度', 'Index')}<input id="qk-dim" type="range" min="0" value="0" /><output id="qk-index"></output></label>
        </div>
        ${vector('Q', '查询', 'Query')}
        ${vector('K', '键', 'Key')}
        <div class="duo qk-legend"><span>${T('点击色条选维度 · 各行独立缩放', 'Click a strip to select a dimension · per-row scale')}</span>
        <span><b>−</b><i></i><b>+</b></span></div>
        <div class="qk-equation" id="qk-dot"></div>
        <strong><em>02</em> ${T('缩放、遮罩，再对整行做 Softmax', 'Scale, mask, then apply row-wise softmax')}</strong>
        <div class="qk-metrics">
          <div><small>Q · K</small><b id="qk-sum"></b></div>
          <div><small id="qk-scale"></small><b id="qk-score"></b></div>
          <div><small>${T('遮罩后', 'Masked score')}</small><b id="qk-logit"></b></div>
          <div><small>${T('权重', 'Weight')} w</small><b id="qk-weight"></b></div>
        </div>
        <div id="qk-softmax"></div><div id="qk-why"></div>
        <strong><em>03</em> ${T('按权重汇总每个词元的 V', 'Add up the weighted values')}</strong>
        ${vector('V', '值', 'Value')}
        ${vector('O', '头输出', 'Head out')}
        <div class="qk-equation" id="qk-add"></div>
        <div id="qk-zero" hidden></div>
      </div>
    </div>
    <div id="qk-links"><a id="qk-atlas" hidden></a><a id="qk-sweep" hidden></a><button id="qk-copy"></button></div>
    <details><summary>${T('展开公式与数据来源', 'Formula and data source')}</summary>
      <div class="qk-equation">A = softmax(QKᵀ / √d + M)　 ·　 O = AV</div>
      <p>${T('Q、K、V 从该层的输入分别投影得到。这里的 Q 和 K 已做归一化和旋转位置编码，V 取自值投影。d 是单头维数。位置从 0 开始，未来列 j > i 的遮罩 M 为 −∞，其余为 0。每行分别归一化，输出 O 还要和其他头拼接后再投影。', 'Q, K and V are projections of this layer’s input. Q and K include normalization and rotary position encoding. V comes from the value projection. d is the head width. Positions start at 0. M is −∞ for future keys j > i and 0 elsewhere. Each row is normalized separately. O is concatenated with the other heads before output projection.')}</p>
      <p>${T('上方的注意力分布是末词跨头平均。单头矩阵按权重平方根着色。双头对比图显示各自的输出，词元贡献等于该头的权重乘以选定维度的 V。计算使用完整向量，页面数值经四舍五入。注意力权重不能直接解释落子原因。', 'The overview averages the last token across heads. Single-head matrix color follows the square root of the weight. The comparison shows two individual outputs. Each key contributes its weight times V at the selected dimension. Computations use full vectors, displayed values are rounded. A weight alone cannot explain a move.')}</p>
      <p>${T('单列遮罩只改当前行。若该列权重 w 小于 1，遮掉后的输出可写作 (O − wV) / (1 − w)。程序直接用其余列的分数重算 Softmax，避免 w 接近 1 时的精度损失。', 'Masking one key changes only this row. For w < 1, the new output is (O − wV) / (1 − w). We recompute softmax over the remaining scores to preserve accuracy near w = 1.')}</p>
    </details>
  </div>`;

  let paired = params.get('pair') === '1',
    pairCells;
  const comparison = makeHeadComparison({
    root: id('comparison'),
    token,
    T,
    fmt,
    percent,
    params,
    selectDim: setDim,
    selectKey: (k) => choose(i, k),
    save: () => state.save(),
  });
  const heads = new Map();
  function getHead(num) {
    if (!heads.has(num)) {
      const decoded = QKVMath.decode(record, state.d, state.layer, num);
      heads.set(num, { vectors: decoded, matrix: QKVMath.attention(decoded) });
    }
    return heads.get(num);
  }
  const data = new Map(),
    loading = new Map();
  window.GomokuQKVData = (index, record) => data.set(index, record);
  function bundled(index) {
    if (data.has(index)) return Promise.resolve(data.get(index));
    if (loading.has(index)) return loading.get(index);
    const request = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = './qkv-data/' + String(index).padStart(2, '0') + '.js';
      script.onload = () =>
        data.has(index) ? resolve(data.get(index)) : reject(Error('Empty record'));
      script.onerror = () => reject(Error('Missing record'));
      document.head.append(script);
    }).finally(() => loading.delete(index));
    loading.set(index, request);
    return request;
  }

  let state,
    vectors,
    matrix,
    record,
    cell,
    visible = false,
    generation = 0;
  let i,
    j,
    head = params.get('head') === '4' ? 4 : 3,
    dim = 0,
    selected = false;
  function indexParam(key, limit, fallback) {
    const x = Number(params.get(key));
    return params.has(key) && Number.isInteger(x) && x >= 0 && x < limit ? x : fallback;
  }
  function appendParams(url) {
    for (const key of ['head', 'qi', 'kj', 'dim', 'pair', 'metric', 'omit', 'order'])
      url.searchParams.delete(key);
    if (paired && (state.view < 4 || GomokuDeep.active)) comparison.appendParams(url);
    if ((!selected && !paired) || (state.view >= 4 && !GomokuDeep.active)) return;
    for (const [key, value] of Object.entries({ head, qi: i, kj: j, dim }))
      if (value >= 0) url.searchParams.set(key, value);
  }
  function set(next) {
    const changed = state?.d !== next.d;
    if (changed || state.layer !== next.layer) {
      heads.clear();
      pairCells = null;
    }
    if (changed) {
      const n = next.d.tokens.length;
      selected = state
        ? head !== 3 || dim !== 0
        : ['head', 'qi', 'kj', 'dim'].some((k) => params.has(k));
      i = state ? n - 1 : indexParam('qi', n, n - 1);
      j = state ? -1 : indexParam('kj', n, -1);
      dim = state ? dim : indexParam('dim', 1024, 0);
      record = vectors = matrix = cell = null;
      id('body').hidden = true;
      id('layers').replaceChildren(
        ...(next.d.layers || [1, 14, 28]).map((number, k) => {
          const button = document.createElement('button');
          button.textContent = 'L' + number;
          button.onclick = () => state.changeLayer(k);
          return button;
        }),
      );
    }
    state = next;
    switches();
    if (visible) load();
  }
  function switches() {
    const unavailable = state.view === 4 || (state.view === 5 && !state.d.qkv);
    id('pair').disabled = unavailable;
    id('pair').setAttribute('aria-pressed', paired);
    id('single').hidden = paired;
    id('comparison').hidden = !paired;
    id('links').hidden = state.view >= 4 && !GomokuDeep.active;
    put('copy', T('复制当前实验链接', 'Copy experiment link'));
    put(
      'heading',
      paired
        ? T('QKV · 两个头怎样读取同一组 K、V？', 'QKV · Two heads, shared keys and values')
        : T('QKV · 一个词元如何读取上下文？', 'QKV · How does one token read its context?'),
    );
    put(
      'instruction',
      paired
        ? T('点选输出维度或下方词元，对照两个头', 'Select a dimension or key to compare heads')
        : T(
            '点矩阵选词元，行选 Q，列选 K 和 V',
            'Click the map to select a query row and a key column',
          ),
    );
    put(
      'best',
      paired ? T('找权重差最大的词', 'Largest weight gap') : T('看最大权重', 'Top weight'),
    );
    for (const [k, button] of Array.from(id('layers').children).entries())
      button.setAttribute('aria-pressed', k === state.layer);
    for (const [k, button] of Array.from(id('heads').children).entries()) {
      button.setAttribute('aria-pressed', !paired && k + 3 === head);
      button.disabled = unavailable;
    }
  }
  async function load() {
    const { d, scene, view, swap } = state;
    const call = ++generation;
    if (view === 4 || (view === 5 && !d.qkv)) {
      put(
        'status',
        view === 4
          ? T(
              '导入文件只有汇总数据。切换到内置棋局可查看 QKV。',
              'Imported runs contain summaries only. Select a built-in position for QKV.',
            )
          : d.qkvSkipped === 'token_limit'
            ? T('当前输入超过 512 个词元，已跳过 QKV。', 'Over 512 tokens. QKV skipped.')
            : T(
                '此本地模型或服务不支持这组注意力头。',
                'This local model or service does not support the selected heads.',
              ),
      );
      return;
    }
    try {
      if (!record) {
        put('status', T('正在载入当前棋局的向量…', 'Loading vectors for this position…'));
        const result = view === 5 ? d.qkv : await bundled(view * 8 + scene * 2 + Number(swap));
        if (call !== generation) return;
        record = result;
        for (const name of ['i', 'j'])
          id(name).replaceChildren(...d.tokens.map((_, k) => new Option(token(k), k)));
      }
      ({ vectors, matrix } = getHead(head));
      dim = Math.min(dim, vectors.width - 1);
      id('dim').max = vectors.width - 1;
      id('dim').value = dim;
      const kv = 'KV' + vectors.kvHead;
      put(
        'status',
        (view === 5
          ? GomokuDeep.fromGame
            ? T('实测复盘', 'Recorded game')
            : T('本机实时推理', 'Local inference')
          : 'Qwen3-Embedding-0.6B') +
          '　·　' +
          vectors.width +
          T(' 维', ' dimensions') +
          '　·　' +
          (paired
            ? T(
                'H3 和 H4 共享 ' + kv + '。不同的 Q 会改变各词元的权重。',
                'H3 and H4 share ' +
                  kv +
                  '. Different queries can give the same value different weights and contributions.',
              )
            : T(
                'H3 和 H4 共享 ' +
                  kv +
                  '。切换头，观察 Q 改变时，同一组 K、V 如何得到不同的权重和输出。',
                'H3 and H4 share ' +
                  kv +
                  '. Switch heads to see how changing Q reweights the same K and V.',
              )),
      );
      if (!paired && view < 4) {
        const example = document.createElement('a');
        example.href =
          '?' +
          (params.get('lang') === 'en' ? 'lang=en&' : '') +
          'pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv';
        example.textContent = T('看示例 · 遮掉「五」 →', 'Try masking 五 →');
        id('status').append(example);
      }
      if (j < 0) j = topKeys()[0];
      id('body').hidden = false;
      id('mask').disabled = vectors.n < 2;
      put('shape', vectors.n + ' × ' + vectors.n);
      if (!paired) drawBase();
      render();
    } catch {
      if (call !== generation) return;
      record = vectors = matrix = cell = null;
      heads.clear();
      pairCells = null;
      id('body').hidden = true;
      put(
        'status',
        T('向量未能载入或与提示词不匹配。', 'Vectors missing or inconsistent with this prompt. '),
      );
      const retry = document.createElement('button');
      retry.textContent = T('重试', 'Retry');
      retry.onclick = () => {
        data.delete(view * 8 + scene * 2 + Number(swap));
        load();
      };
      id('status').append(retry);
    }
  }
  function topKeys() {
    const start = i * vectors.n;
    return Array.from({ length: i + 1 }, (_, k) => k)
      .sort((a, b) => matrix.weights[start + b] - matrix.weights[start + a])
      .slice(0, 4);
  }

  const base = document.createElement('canvas');
  function drawBase() {
    const n = vectors.n;
    const step = Math.max(2, Math.ceil(800 / n));
    const size = step * n;
    base.width = base.height = size;
    const ctx = base.getContext('2d');
    ctx.fillStyle = '#f1f2f0';
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = '#e1e6e3';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 0; x < 2 * size; x += 20) {
      ctx.moveTo(x, 0);
      ctx.lineTo(0, x);
    }
    ctx.stroke();
    for (let r = 0; r < n; r++)
      for (let c = 0; c <= r; c++) {
        const t = Math.sqrt(matrix.weights[r * n + c]);
        ctx.fillStyle =
          'rgb(' + (246 - 175 * t) + ',' + (242 - 210 * t) + ',' + (255 - 108 * t) + ')';
        ctx.fillRect(c * step, r * step, step, step);
      }
    for (let p = 10; p < n; p += 10) {
      ctx.fillStyle = 'rgba(57,41,100,.08)';
      ctx.fillRect(p * step, 0, 2, size);
      ctx.fillRect(0, p * step, size, 2);
    }
    const map = id('map');
    map.width = map.height = size;
  }
  function drawCell() {
    const ctx = id('map').getContext('2d'),
      size = base.width,
      step = size / vectors.n;
    const x = (j + 0.5) * step,
      y = (i + 0.5) * step;
    ctx.drawImage(base, 0, 0);
    for (const [color, left, top, width, height] of [
      ['#6845c7', 0, y - 2, size, 4],
      ['#038776', x - 2, 0, 4, size],
    ]) {
      ctx.fillStyle = color;
      ctx.fillRect(left, top, width, height);
    }
    const radius = Math.max(step * 0.65, 12);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.lineWidth = 9;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#202d2b';
    ctx.stroke();
    put('row', 'Q ↓  #' + i);
    put('col', 'K / V →  #' + j);
    id('map').setAttribute('aria-description', hint(i, j));
    put('hint', hint(i, j));
  }
  function hint(row, col) {
    return (
      token(row) +
      ' → ' +
      token(col) +
      '　' +
      (col > row ? T('被遮罩', 'Masked') : percent(matrix.weights[row * vectors.n + col]))
    );
  }
  function pointer(e) {
    const r = e.currentTarget.getBoundingClientRect(),
      n = vectors.n;
    const pos = (t) => Math.min(n - 1, Math.max(0, Math.floor(t * n)));
    return [pos((e.clientY - r.top) / r.height), pos((e.clientX - r.left) / r.width)];
  }
  function strip(name, values) {
    const bar = id(name),
      ctx = bar.getContext('2d');
    const step = bar.width / values.length,
      h = bar.height;
    const max = Math.max(...values.map((v) => Math.abs(v))) || 1;
    ctx.fillStyle = '#f2f2ef';
    ctx.fillRect(0, 0, bar.width, h);
    for (let k = 0; k < values.length; k++) {
      ctx.fillStyle = values[k] < 0 ? '#d46620' : '#6642c2';
      ctx.globalAlpha = Math.sqrt(Math.abs(values[k]) / max);
      ctx.fillRect(k * step, 0, step * 0.91, h);
    }
    ctx.globalAlpha = 1;
    const mark = Math.max(step, 10),
      mid = (dim + 0.5) * step;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 10;
    ctx.strokeRect(mid - mark / 2, 3, mark, h - 6);
    ctx.strokeStyle = '#162e2d';
    ctx.lineWidth = 5;
    ctx.strokeRect(mid - mark / 2, 3, mark, h - 6);
    put(name + '-val', fmt(values[dim]));
  }
  function contributions() {
    const { query, key, value, output, products, weight, contribution, sent } = cell;
    strip('Q', query);
    strip('K', key);
    strip('V', value);
    strip('O', output);
    put('index', dim + ' / ' + (vectors.width - 1));
    const c = '[' + dim + ']';
    put(
      'dot',
      'Q' +
        c +
        ' × K' +
        c +
        ' = ' +
        fmt(query[dim]) +
        ' × ' +
        fmt(key[dim]) +
        ' ≈ ' +
        fmt(products[dim]),
    );
    put(
      'add',
      'w × V' +
        c +
        ' ≈ ' +
        fmt(weight) +
        ' × ' +
        fmt(value[dim]) +
        ' ≈ ' +
        fmt(contribution[dim]) +
        '\nO' +
        c +
        ' ≈ ' +
        fmt(contribution[dim]) +
        ' + (' +
        fmt(output[dim] - contribution[dim]) +
        ') ≈ ' +
        fmt(output[dim]) +
        T('　（本列 + 其余列）', '　(this key + all others)'),
    );
    id('zero').hidden = sent === output;
    if (sent !== output)
      put(
        'zero',
        T(
          '已关闭 L14 · H3。上方 O 是干预前的结果，送入输出投影的整个头向量已置零。',
          'L14 · H3 is ablated. O above is pre-intervention. The entire head is zeroed before output projection.',
        ) +
          '  O' +
          c +
          ' → 0',
      );
  }
  function showContext(target, k) {
    const tokens = state.d.tokens;
    const word = document.createElement('mark');
    word.textContent = tokens[k];
    id(target).replaceChildren(
      (k > 7 ? '…' : '') + tokens.slice(Math.max(0, k - 7), k).join(''),
      word,
      tokens.slice(k + 1, k + 7).join('') + (k + 7 < tokens.length ? '…' : ''),
    );
  }
  function showSoftmax(n) {
    const row = matrix.scores.subarray(i * n, (i + 1) * n);
    const max = Math.max(...row);
    let total = 0;
    for (const score of row) total += Math.exp(score - max);
    const term = cell.masked ? '−∞' : fmt(cell.score - max);
    put(
      'softmax',
      'w = exp(' +
        term +
        ') / ' +
        fmt(total) +
        ' ≈ ' +
        fmt(cell.weight) +
        T('　（每项先减去行最大值）', '　(scores shifted by the row maximum)'),
    );
  }
  function linkSweep() {
    const { view, scene, swap } = state;
    const atlas = id('atlas');
    atlas.hidden = view !== 0 && !GomokuDeep.active;
    if (!atlas.hidden) {
      const url = new URL('./atlas.html', location.href);
      const opts = {
        p: scene + 1,
        swap: Number(swap),
        layer: state.d.layers[state.layer],
        head,
        token: j,
        mode: 'token',
        ...(paired
          ? { pair: 1, layer2: state.d.layers[state.layer], head2: head === 3 ? 4 : 3 }
          : {}),
      };
      if (params.get('lang') === 'en') url.searchParams.set('lang', 'en');
      for (const [key, value] of Object.entries(opts)) url.searchParams.set(key, value);
      atlas.href = GomokuDeep.carry(url).href;
      atlas.textContent = paired
        ? T('对照关闭 H3 和 H4 后的落子 →', 'Compare moves with H3 and H4 off →')
        : T('从末词比较 448 个头 →', 'Compare 448 heads at the final token →');
    }
    const link = id('sweep');
    link.hidden = view !== 0 && view !== 3 && !GomokuDeep.active;
    if (link.hidden) return;
    const url = new URL('./sweep.html', location.href);
    const opts = {
      p: scene + 1,
      swap: Number(swap),
      head: view === 3 ? 3 : head,
      keep: view === 3 ? 0 : 100,
    };
    if (state.layer === 1 && i === vectors.n - 1) opts.dim = dim;
    if (params.get('lang') === 'en') url.searchParams.set('lang', 'en');
    for (const [key, value] of Object.entries(opts)) url.searchParams.set(key, value);
    link.href = GomokuDeep.carry(url).href;
    link.textContent = T(
      '缩放 L14 · H' + opts.head + ' 看落子 →',
      'Scale L14 · H' + opts.head + ' and see moves →',
    );
  }
  function render() {
    const { width, n } = vectors;
    const ablated = state.view === 3 && state.d.layers[state.layer] === 14;
    id('i').value = i;
    id('j').value = j;
    linkSweep();
    showContext('query-text', i);
    showContext('key-text', j);
    if (paired) {
      if (!pairCells || pairCells[0].row !== i) {
        pairCells = [3, 4].map((num) => {
          const source = getHead(num);
          return QKVMath.read(source.vectors, source.matrix, i, j, ablated && num === 3);
        });
      }
      comparison.update(...pairCells, j, dim);
      return;
    }
    cell = QKVMath.read(vectors, matrix, i, j, ablated && head === 3);
    showSoftmax(n);
    drawCell();
    const top = topKeys();
    id('rank').replaceChildren(
      ...top.map((k) => {
        const b = document.createElement('button');
        const title = document.createElement('span');
        title.textContent = token(k);
        const bar = document.createElement('span'),
          value = document.createElement('span');
        bar.style.setProperty('--share', 100 * cell.weights[k] + '%');
        value.textContent = percent(cell.weights[k]);
        b.append(title, bar, value);
        b.setAttribute('aria-pressed', j === k);
        b.onclick = () => {
          choose(i, k);
          id('rank').children[top.indexOf(k)].focus({ preventScroll: true });
        };
        return b;
      }),
    );
    put('sum', fmt(cell.dot));
    put('scale', '÷ √' + width);
    put('score', fmt(cell.dot / Math.sqrt(width)));
    put('logit', cell.masked ? '−∞' : fmt(cell.score));
    put('weight', percent(cell.weight));
    id('why').classList.toggle('masked', cell.masked);
    put(
      'why',
      cell.masked
        ? '#' +
            j +
            ' > #' +
            i +
            T(
              '，查询看不到未来词元。遮罩将分数设为 −∞，因此这一列贡献为 0。',
              ' is in the future. The mask sets the score to −∞, so the contribution is zero.',
            )
        : T(
            '把 ' +
              width +
              ' 项乘积相加得到点积。第 ' +
              i +
              ' 行有 ' +
              (i + 1) +
              ' 个可见位置，权重之和为 1。',
            'The dot product sums ' +
              width +
              ' products. The ' +
              (i + 1) +
              ' visible positions in row ' +
              i +
              ' have total weight 1.',
          ),
    );
    contributions();
  }
  function choose(row, col) {
    i = row;
    j = col;
    selected = true;
    if (matrix) render();
    state.save();
  }
  function setDim(x) {
    dim = x;
    selected = true;
    id('dim').value = dim;
    linkSweep();
    if (paired) comparison.update(...pairCells, j, dim);
    else contributions();
    state.save();
  }
  id('map').onclick = (e) => choose(...pointer(e));
  id('map').onpointermove = (e) => put('hint', hint(...pointer(e)));
  id('map').onpointerleave = () => {
    if (matrix) put('hint', hint(i, j));
  };
  id('map').onkeydown = (e) => {
    const dir = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[
      e.key
    ];
    if (!dir) return;
    e.preventDefault();
    const bound = (x) => Math.min(vectors.n - 1, Math.max(x, 0));
    choose(bound(i + dir[0]), bound(j + dir[1]));
  };
  id('i').onchange = (e) => choose(Number(e.target.value), j);
  id('j').onchange = (e) => choose(i, Number(e.target.value));
  id('best').onclick = () => choose(i, paired ? comparison.biggest() : topKeys()[0]);
  id('mask').onclick = () => {
    const r = Math.min(i, vectors.n - 2);
    choose(r, r + 1);
  };
  id('end').onclick = () => {
    i = vectors.n - 1;
    choose(i, topKeys()[0]);
  };
  id('dim').oninput = (e) => setDim(Number(e.target.value));
  for (const key of ['Q', 'K', 'V', 'O']) {
    id(key).onclick = (e) => {
      const b = e.currentTarget.getBoundingClientRect();
      setDim(
        Math.max(
          0,
          Math.min(vectors.width - 1, Math.floor((vectors.width * (e.clientX - b.left)) / b.width)),
        ),
      );
    };
  }
  id('pair').onclick = () => {
    paired = !paired;
    selected = true;
    switches();
    load();
    state.save();
  };
  id('copy').onclick = async () => {
    selected = true;
    const url = state.getShareLink();
    try {
      await navigator.clipboard.writeText(url);
      put('copy', T('已复制', 'Copied'));
      setTimeout(() => put('copy', T('复制当前实验链接', 'Copy experiment link')), 1600);
    } catch {
      window.prompt(T('复制以下链接', 'Copy this link'), url);
    }
  };
  for (const [k, b] of Array.from(id('heads').children).entries()) {
    b.onclick = () => {
      paired = false;
      head = k + 3;
      selected = true;
      switches();
      load();
      state.save();
    };
  }
  function reveal() {
    if (!visible) {
      visible = true;
      if (state) load();
    }
  }
  if (location.hash === '#qkv' || !('IntersectionObserver' in window)) reveal();
  else {
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((x) => x.isIntersecting)) {
          obs.disconnect();
          reveal();
        }
      },
      { rootMargin: '300px' },
    );
    obs.observe(root);
  }
  document.getElementById('jump-qkv').addEventListener('click', reveal);
  return {
    set,
    appendParams,
    focusKey(k) {
      choose(state.d.tokens.length - 1, k);
      reveal();
    },
  };
})();
