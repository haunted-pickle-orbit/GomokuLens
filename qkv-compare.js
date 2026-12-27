// Compare the same query and key across the two heads sharing K and V.
// All numbers here precede any intervention at the output projection.
function makeHeadComparison({ root, T, token, fmt, percent, params, selectKey, selectDim, save }) {
  const get = (key) => root.querySelector('#hc-' + key);
  const set = (key, value) => {
    get(key).textContent = value;
  };
  const signed = (x) => (x > 0 ? '+' : '') + fmt(x);
  const colors = ['#6948bf', '#087f75'];
  let terms = params.get('metric') === 'term',
    omit = params.get('omit') === '1',
    ordered = params.get('order') === 'pos';
  let result, picked, dim, a, b;
  const lines = [
    ['w', T('注意力权重 w', 'Attention weight w')],
    ['term', T('本词贡献 w × V', 'This key · w × V')],
    ['pos', T('全部正贡献', 'Positive sum')],
    ['neg', T('全部负贡献', 'Negative sum')],
    ['out', T('合计 O', 'Total O')],
  ];
  const metricRow = ([key, label]) =>
    `<tr class="hc-${key}"><th scope="row">${label}</th><td id="hc-${key}3"></td><td id="hc-${key}4"></td></tr>`;
  root.innerHTML = `
  <div class="hc-vectors">
    <div class="duo">
      <strong>${T('对照两个头的输出向量', 'Compare both output vectors')}</strong>
      <div class="hc-tools">
        <label>${T('维度', 'Index')}<input id="hc-dim" type="range" min="0"><output id="hc-index"></output></label>
        <button id="hc-peak">${T('找输出差最大的维度', 'Largest output gap')}</button>
      </div>
    </div>
    <div class="hc-plots">
      ${[3, 4].map((h) => `<b class="hc-h${h}">H${h}</b><canvas height="104" width="2048" id="hc-plot${h}" aria-hidden="true"></canvas><output class="hc-h${h}" id="hc-num${h}"></output>`).join('')}
    </div>
    <div class="duo hc-sub"><span id="hc-scale"></span><span id="hc-hover"></span></div>
  </div>
  <div id="hc-ablation" hidden></div>
  <div class="hc-columns">
    <div class="hc-list">
      <div class="duo">
        <strong>${T('各词元的作用', 'Inspect each key')}</strong>
        <div class="qk-switch"><button id="hc-weights">${T('权重', 'Weight')}</button><button id="hc-terms">${T('对输出的贡献', 'Contribution')}</button></div>
      </div>
      <div class="hc-sub duo"><button id="hc-sort"></button><span id="hc-count"></span></div>
      <div class="hc-grid hc-label"><span>${T('词元', 'Key')}</span><b class="hc-h3">H3</b><b class="hc-h4">H4</b></div>
      <div id="hc-rows" tabindex="0" role="group" aria-label="${T('词元对比，按上下方向键选择', 'Keys, use up or down arrows to select')}"></div>
      <div class="hc-sub" id="hc-legend"></div>
    </div>
    <div class="hc-detail">
      <div class="duo"><strong id="hc-key"></strong><span id="hc-value"></span></div>
      <table>
        <thead><tr><td id="hc-label"></td><th scope="col" class="hc-h3">H3</th><th scope="col" class="hc-h4">H4</th></tr></thead>
        <tbody>${lines.map(metricRow).join('')}</tbody>
      </table>
      <div id="hc-experiment">
        <div class="duo"><b>${T('如果遮掉这个词元呢？', 'What if we mask this key?')}</b><button id="hc-omit"></button></div>
        <div id="hc-change" aria-live="polite" hidden>
          <div class="hc-effects">${[3, 4].map((h) => `<div><b class="hc-h${h}">H${h}</b> <strong id="hc-after${h}"></strong><div id="hc-delta${h}"></div></div>`).join('')}</div>
          <p id="hc-reason"></p>
        </div>
        <p id="hc-note"></p>
      </div>
    </div>
  </div>`;

  function plots() {
    const { width } = a;
    const extent = Math.max(...a.output.map(Math.abs), ...b.output.map(Math.abs));
    get('dim').max = width - 1;
    get('dim').value = dim;
    set('index', dim + ' / ' + (width - 1));
    set(
      'scale',
      T(
        '两个头共用纵轴，向上为正，向下为负。',
        'Shared scale, positive above zero, negative below.',
      ) +
        ' ±' +
        fmt(extent),
    );
    hover(dim);
    for (const [idx, cell] of [a, b].entries()) {
      const h = idx + 3,
        canvas = get('plot' + h),
        ctx = canvas.getContext('2d');
      const w = canvas.width,
        mid = canvas.height / 2,
        step = w / width;
      ctx.clearRect(0, 0, w, 2 * mid);
      ctx.fillStyle = '#dfe3e0';
      ctx.fillRect(0, mid - 1, w, 2);
      for (let x = 0; x < width; x++) {
        const bar = ((mid - 4) * cell.output[x]) / (extent || 1);
        ctx.fillStyle = colors[idx];
        ctx.fillRect(step * x + step * 0.1, mid, step * 0.8, -bar);
      }
      const tick = Math.max(5, step),
        start = Math.max(0, Math.min(w - tick, (dim + 0.5) * step - tick / 2));
      ctx.fillStyle = 'rgba(26,44,39,0.10)';
      ctx.fillRect(start, 0, tick, 2 * mid);
      ctx.strokeStyle = '#253932';
      ctx.lineWidth = 3;
      ctx.strokeRect(start + 1.5, 1.5, tick - 3, mid * 2 - 3);
      set('num' + h, fmt(cell.output[dim]));
    }
  }
  function hover(k) {
    set('hover', 'O[' + k + ']   H3 ' + fmt(a.output[k]) + '   ·   H4 ' + fmt(b.output[k]));
  }
  function bar(h, x, max, masked) {
    const span = document.createElement('span');
    const track = document.createElement('span'),
      fill = document.createElement('i');
    track.className = 'hc-track';
    if (terms) track.classList.add('hc-signed');
    const pct = ((terms ? 50 : 100) * x) / (max || 1);
    fill.style.width = Math.abs(pct) + '%';
    fill.style.left = (terms ? 50 : 0) + Math.min(pct, 0) + '%';
    fill.style.background = colors[h - 3];
    track.append(fill);
    span.append(track, masked ? '—' : terms ? signed(x) : percent(x));
    return span;
  }
  function list() {
    const left = terms ? 'c3' : 'w3',
      right = terms ? 'c4' : 'w4';
    const magnitude = (r) => Math.max(Math.abs(r[left]), Math.abs(r[right]));
    const rows = result.rows.slice();
    if (!ordered) rows.sort((x, y) => magnitude(y) - magnitude(x) || x.k - y.k);
    const max = Math.max(...rows.map(magnitude));
    set(
      'legend',
      terms
        ? T('以 0 为中心，负贡献向左，正贡献向右。', 'Negative left, positive right. Scale ') +
            ' ±' +
            fmt(max)
        : T('两列共用刻度，条长表示注意力权重。', 'Same scale for both heads. ') +
            ' 0 – ' +
            percent(max),
    );
    set('count', a.row + 1 + ' / ' + rows.length + T(' 个可见位置', ' visible keys'));
    set(
      'sort',
      ordered
        ? T('原文顺序 ⇅', 'Position ⇅')
        : terms
          ? T('按贡献绝对值 ↓', 'Absolute contribution ↓')
          : T('按较大权重 ↓', 'Highest weight ↓'),
    );
    get('sort').title = ordered
      ? T('切换到按两头中的较大值排序', 'Rank by the larger magnitude across heads')
      : T('切换到原文顺序', 'Use prompt order');
    get('terms').setAttribute('aria-pressed', terms);
    get('weights').setAttribute('aria-pressed', !terms);
    const box = get('rows');
    const focus = box.contains(document.activeElement);
    const child = rows.map((r) => {
      const item = document.createElement('button');
      item.dataset.key = r.k;
      item.className = 'hc-grid';
      item.tabIndex = r.k === picked ? 0 : -1;
      item.setAttribute('aria-pressed', r.k === picked);
      const label = document.createElement('span');
      label.textContent = token(r.k);
      item.title = label.textContent;
      if (r.masked) {
        item.classList.add('hc-muted');
        item.title += ' · ' + T('已遮罩', 'Masked');
      }
      item.append(label, bar(3, r[left], max, r.masked), bar(4, r[right], max, r.masked));
      item.setAttribute(
        'aria-label',
        item.title +
          (r.masked
            ? ''
            : ', H3 ' + item.children[1].textContent + ', H4 ' + item.children[2].textContent),
      );
      return item;
    });
    box.replaceChildren(...child);
    focusRow(box, focus);
  }
  function focusRow(box, focus) {
    const current = box.querySelector('[aria-pressed="true"]');
    if (focus) current.focus({ preventScroll: true });
    const offset = current.offsetTop - box.scrollTop;
    if (offset < 0 || offset + current.offsetHeight > box.clientHeight)
      box.scrollTop = current.offsetTop - box.clientHeight / 2;
  }
  function effect() {
    const row = result.rows[picked];
    const only = result.h3.without === null;
    const unavailable = only || row.masked;
    const button = get('omit');
    button.disabled = unavailable;
    button.setAttribute('aria-pressed', omit && !unavailable);
    set(
      'omit',
      unavailable
        ? T('无法再遮罩', 'Unavailable')
        : omit
          ? T('收起结果', 'Hide result')
          : T('遮掉并重算', 'Mask & recalculate'),
    );
    get('change').hidden = !omit || unavailable;
    set(
      'note',
      only
        ? T(
            '这一行只有一个可见词元。全部遮掉后，Softmax 无法归一化。',
            'This is the only visible key. Masking all keys leaves no valid softmax.',
          )
        : row.masked
          ? T(
              '这个词元位于未来，已经被因果遮罩排除。它对当前行的贡献为 0。',
              'This future key is already masked. It contributes zero to the current row.',
            )
          : T(
              '只在当前行重新分配权重，保留原始 Q、K、V。此实验不重算落子。',
              'Reweight this row only, holding Q, K and V fixed. The move is not recomputed.',
            ),
    );
    if (omit && !unavailable) {
      for (const h of [3, 4]) {
        const x = result['h' + h];
        set('after' + h, fmt(x.output) + ' → ' + fmt(x.without));
        set('delta' + h, 'Δ ' + signed(x.delta));
      }
      const opposite = result.h3.delta * result.h4.delta < 0;
      set(
        'reason',
        opposite
          ? T(
              '这个 V 分量介于两个头的原输出之间。去掉它后，较高的加权平均值上升，较低的下降。',
              'The value lies between the two original weighted means. Removing it shifts the means in opposite directions.',
            )
          : T(
              '其余词元重新分配全部权重。移除低于原平均值的分量会拉高输出，移除高于平均值的分量会拉低输出。',
              'Remaining weights are normalized again. Removing a value below the mean raises the output. Removing one above lowers it.',
            ),
      );
    }
  }
  function update(first, second, j, d) {
    const sameList = a === first && (!terms || dim === d);
    const samePlots = a === first && dim === d;
    const last = picked;
    a = first;
    b = second;
    picked = j;
    dim = d;
    result = QKVMath.compare({ a, b, j, dim });
    if (!samePlots) plots();
    if (!sameList) list();
    else if (last !== j) {
      // A key selection never changes either distribution.
      const box = get('rows');
      for (const k of [last, j]) {
        const button = box.querySelector('[data-key="' + k + '"]');
        button.tabIndex = k === j ? 0 : -1;
        button.setAttribute('aria-pressed', k === j);
      }
      focusRow(box, box.contains(document.activeElement));
    }
    const row = result.rows[j];
    set('key', T('选中 ', 'Selected ') + token(j));
    set('value', T('共享 ', 'Shared ') + 'V[' + dim + '] = ' + fmt(row.value));
    set('label', T('维度 ', 'Index ') + dim);
    for (const h of [3, 4]) {
      const x = result['h' + h];
      set('w' + h, percent(row['w' + h]));
      set('term' + h, signed(row['c' + h]));
      set('pos' + h, signed(x.positive));
      set('neg' + h, signed(x.negative));
      set('out' + h, fmt(x.output));
    }
    get('ablation').hidden = a.sent === a.output;
    if (a.sent !== a.output)
      set(
        'ablation',
        T(
          'H3 已关闭。图表比较干预前的结果，实际送入输出投影的 H3 为全零。',
          'H3 is ablated. Charts show pre-intervention values. The projection actually receives zeros from H3.',
        ),
      );
    effect();
  }
  function appendParams(url) {
    url.searchParams.set('pair', 1);
    if (terms) url.searchParams.set('metric', 'term');
    if (omit) url.searchParams.set('omit', 1);
    if (ordered) url.searchParams.set('order', 'pos');
  }
  for (const h of [3, 4]) {
    const canvas = get('plot' + h);
    const at = (e) => {
      const box = canvas.getBoundingClientRect();
      return Math.max(
        0,
        Math.min(a.width - 1, Math.floor(((e.clientX - box.left) * a.width) / box.width)),
      );
    };
    canvas.onclick = (e) => selectDim(at(e));
    canvas.onpointermove = (e) => hover(at(e));
    canvas.onpointerleave = () => hover(dim);
  }
  get('dim').oninput = (e) => selectDim(Number(e.target.value));
  get('peak').onclick = () => selectDim(result.peak);
  get('rows').onclick = (e) => {
    const button = e.target.closest('button');
    if (button) selectKey(Number(button.dataset.key));
  };
  get('rows').onkeydown = (e) => {
    const k = e.key;
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(k)) return;
    e.preventDefault();
    const list = get('rows'),
      current = list.querySelector('[aria-pressed=true]');
    const next =
      k === 'Home'
        ? list.firstElementChild
        : k === 'End'
          ? list.lastElementChild
          : k === 'ArrowUp'
            ? current.previousElementSibling
            : current.nextElementSibling;
    if (next) selectKey(Number(next.dataset.key));
  };
  get('weights').onclick = () => {
    terms = false;
    list();
    save();
  };
  get('terms').onclick = () => {
    terms = true;
    list();
    save();
  };
  get('sort').onclick = () => {
    ordered = !ordered;
    list();
    save();
  };
  get('omit').onclick = () => {
    omit = !omit;
    effect();
    save();
  };
  return { update, appendParams, biggest: () => result.biggest };
}
