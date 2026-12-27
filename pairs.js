// Two single-head measurements can always be compared. Only recorded pairs get a joint row.
function GomokuPairsView({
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
  update,
  openSingle,
  download,
}) {
  const measured = pairData.heads;
  const pairs = GomokuPairsMath.analyze(pairData, samples, runs);
  const styles = {
    stable: T('首选始终不变', 'Same throughout'),
    joint: T('仅一起关才改选', 'Only together'),
    restore: T('一起关恢复原选', 'Original restored'),
    other: T('单关与双关均有改选', 'Switch in both tests'),
  };
  const scenarios = {
    win: { index: 2, a: 21, b: 82 },
    miss: { index: 5, a: 51, b: 210 },
    restore: { index: 2, a: 21, b: 211 },
    five: { index: 0, a: 434, b: 106, token: 0 },
  };
  const short = (h) => tag(h).replace(' · ', ' ');
  const leaf = (text, cls = '') => {
    const node = document.createElement('span');
    node.className = cls;
    node.textContent = text;
    return node;
  };
  function tagTrial(n, a, b) {
    return {
      base: T('原模型', 'Original'),
      first: T('只关 ', 'Off ') + short(a),
      second: T('只关 ', 'Off ') + short(b),
      both: T('同时关闭', 'Both off'),
    }[n];
  }
  const percent = (n) => (Math.abs(n) < 0.00005 && n > 0 ? '<0.01%' : pct(n));
  function maxGap(i, a, b) {
    const gaps = Array.from(runs[i][a].attention, (x, j) => Math.abs(x - runs[i][b].attention[j]));
    return gaps.indexOf(Math.max(...gaps));
  }
  function trials(i, a, b) {
    const first = runs[i][a],
      second = runs[i][b];
    return {
      base: { probs: samples[i].probs, pick: first.base, tv: 0 },
      first,
      second,
      both: pairs.get(i, a, b),
    };
  }
  let state;
  const selects = [id('firstHead'), id('secondHead')];
  function initSelect(el, key) {
    const group = (label, items) => {
      if (!items.length) return;
      const section = document.createElement('optgroup');
      section.label = label;
      for (const n of items) section.append(new Option(short(n), n));
      el.append(section);
    };
    group(T('双头已实测', 'Joint trials'), measured);
    for (let l = 1; l <= 28; l++)
      group(
        'L' + l + T(' · 仅单关', ' · Single only'),
        summary.filter((h) => h.layer === l && !measured.includes(h.k)).map((h) => h.k),
      );
    el.onchange = () => choose({ ...state, [key]: Number(el.value) });
  }
  function choose({ index, a, b, token }) {
    if (a === b) return;
    update({
      index,
      a,
      b,
      token: token ?? maxGap(index, a, b),
      trial: pairs.get(index, a, b) ? 'both' : 'first',
    });
  }
  function preset(example) {
    const spec = scenarios[example];
    choose(spec);
  }
  function drawControls() {
    const { a, b, index } = state;
    for (const [j, el] of selects.entries()) {
      el.value = j ? b : a;
      const blocked = el.querySelector('option:disabled');
      if (blocked) blocked.disabled = false;
      el.querySelector('option[value="' + (j ? a : b) + '"]').disabled = true;
    }
    for (const btn of id('pairExamples').querySelectorAll('button')) {
      const spec = scenarios[btn.dataset.example];
      btn.setAttribute(
        'aria-pressed',
        index === spec.index &&
          a === spec.a &&
          b === spec.b &&
          (spec.token === undefined || state.token === spec.token),
      );
    }
    put('toFirst', T('单看 ', 'Inspect ') + short(a) + ' ↗');
    put('toSecond', T('单看 ', 'Inspect ') + short(b) + ' ↗');
    const l = summary[a].layer,
      layer = [1, 14, 28].indexOf(l);
    const qkv = id('twoQKV');
    qkv.hidden = !(
      layer >= 0 &&
      summary[b].layer === l &&
      [3, 4].includes(summary[a].head) &&
      [3, 4].includes(summary[b].head)
    );
    if (!qkv.hidden)
      qkv.href = link(
        'index',
        {
          p: 1 + Math.floor(index / 2),
          swap: index % 2,
          layer,
          head: summary[a].head,
          pair: 1,
          kj: state.token,
          qi: samples[index].ids.length - 1,
        },
        'qkv',
      );
  }
  function drawTrials(q) {
    const { a, b, index, trial } = state;
    const { opts } = samples[index];
    id('trialCols').replaceChildren(
      leaf(T('干预条件', 'Trial')),
      ...opts.map((s, c) => {
        const label = leaf(names[c] + ' ' + s);
        label.style.color = colors[c];
        return label;
      }),
      leaf(T('首选', 'Pick')),
    );
    for (const button of id('trials').children) {
      const type = button.dataset.trial,
        row = q[type];
      button.disabled = !row;
      button.setAttribute('aria-pressed', trial === type);
      const title = leaf(tagTrial(type, a, b));
      const cells = opts.map((s, c) => {
        if (!row) return leaf('—');
        const value = leaf(percent(row.probs[c]), 'chance' + (row.pick === c ? ' strongest' : ''));
        value.style.setProperty('--bar', colors[c]);
        value.style.setProperty('--amount', row.probs[c] * 100 + '%');
        return value;
      });
      const winner = leaf(row ? opts[row.pick] : '—', 'choice');
      if (row) winner.style.color = colors[row.pick];
      button.setAttribute(
        'aria-label',
        [
          title.textContent,
          ...opts.map((coord, i) => coord + ' ' + cells[i].textContent),
          T('首选 ', 'Pick ') + winner.textContent,
        ].join(' · '),
      );
      button.replaceChildren(title, ...cells, winner);
    }
    const note = id('pairExplanation');
    note.dataset.kind = q.both?.kind || 'none';
    const original = opts[q.base.pick],
      pick = opts[q.both?.pick];
    note.textContent = !q.both
      ? T(
          '这对头尚未做联合实测。可比较两次单独关闭的结果，或在组合图中选一对已实测的头。',
          'This pair has no joint run. Compare the two single trials or choose a measured pair in the grid.',
        )
      : q.both.kind === 'joint'
        ? T(
            '分别关闭都选 ' + original + '。一起关闭才改选 ' + pick + '。',
            'Both single trials keep ' +
              original +
              '. Only the joint run switches to ' +
              pick +
              '.',
          )
        : q.both.kind === 'restore'
          ? T(
              '单独关闭时出现改选。一起关闭又选回 ' + original + '。',
              'At least one single trial switches. Together they restore ' + original + '.',
            )
          : q.both.kind === 'stable'
            ? T(
                '四次都选 ' + original + '，可以比较各列的概率变化。',
                'All four trials pick ' + original + '. Compare probabilities within each column.',
              )
            : T(
                '单独关闭时已有改选。一起关闭后，首选从 ' + original + ' 变为 ' + pick + '。',
                'A single trial already changes the pick. Turning off both shifts ' +
                  original +
                  ' to ' +
                  pick +
                  '.',
              );
  }
  function drawAttention() {
    const { index, a, b, token } = state;
    const rows = [runs[index][a].attention, runs[index][b].attention];
    const s = samples[index];
    const label = (j) => '#' + j + '「' + clean(s.tokens[j]) + '」';
    const delta = 100 * Math.abs(rows[0][token] - rows[1][token]);
    put('pairToken', label(token));
    put(
      'tokenGap',
      T('权重相差 ', 'Gap ') +
        (delta > 0 && delta < 0.005 ? '<0.01' : delta.toFixed(2)) +
        T(' 个百分点', ' pp'),
    );
    id('attentionBars').replaceChildren(
      ...rows.map((row, n) => {
        const h = n ? b : a;
        const bar = document.createElement('div');
        const band = leaf('', 'aBand');
        band.style.setProperty('--w', 100 * row[token] + '%');
        bar.append(leaf((n ? '② ' : '① ') + short(h)), band, leaf(percent(row[token])));
        return bar;
      }),
    );
    const box = id('pairTokens');
    if (box.dataset.index !== String(index)) {
      box.dataset.index = index;
      box.replaceChildren(
        ...s.tokens.map((t, j) => {
          const btn = document.createElement('button');
          btn.textContent = clean(t);
          btn.dataset.j = j;
          btn.onclick = () => update({ token: j });
          return btn;
        }),
      );
    }
    const peak = Math.max(...rows[0], ...rows[1]);
    Array.from(box.children).forEach((btn, j) => {
      const x = rows[0][j],
        y = rows[1][j];
      const gap = (x - y) / peak;
      btn.style.backgroundColor =
        'color-mix(in srgb, ' +
        (gap > 0 ? '#087e70' : '#7051bc') +
        ' ' +
        54 * Math.sqrt(Math.abs(gap)) +
        '%,#f0f2ef)';
      btn.title =
        label(j) + ' · ' + short(a) + ' ' + percent(x) + ' · ' + short(b) + ' ' + percent(y);
      btn.setAttribute('aria-label', btn.title);
      btn.setAttribute('aria-pressed', j === token);
      btn.tabIndex = token === j ? 0 : -1;
    });
  }
  const gridCells = [];
  function initMatrix() {
    const box = id('jointGrid');
    box.append(leaf('① / ②'));
    for (const h of measured) box.append(leaf(short(h).replace(' ', '\n')));
    for (const h of measured) {
      box.append(leaf(short(h)));
      for (const j of measured) {
        if (j === h) {
          box.append(leaf('–', 'diagonal'));
          continue;
        }
        const btn = document.createElement('button');
        btn.dataset.first = h;
        btn.dataset.second = j;
        btn.onclick = () => {
          choose({ index: state.index, a: h, b: j, token: state.token });
          if (matchMedia('(max-width:875px)').matches)
            id('pairControls').scrollIntoView({ block: 'start' });
        };
        box.append(btn);
        gridCells.push({ btn, h, j });
      }
    }
    box.onkeydown = (e) => {
      const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[
        e.key
      ];
      if (!step || !e.target.matches('button')) return;
      e.preventDefault();
      let r = measured.indexOf(+e.target.dataset.first),
        c = measured.indexOf(+e.target.dataset.second);
      do {
        r += step[0];
        c += step[1];
      } while (r === c);
      box
        .querySelector('[data-first="' + measured[r] + '"][data-second="' + measured[c] + '"]')
        ?.focus();
    };
  }
  function drawMatrix() {
    const { index, a, b } = state,
      s = samples[index];
    const counts = { stable: 0, joint: 0, restore: 0, other: 0 };
    for (const { btn, h, j } of gridCells) {
      const outcome = pairs.get(index, h, j),
        selected = h === a && j === b;
      if (h < j) counts[outcome.kind]++;
      btn.dataset.kind = outcome.kind;
      btn.setAttribute('aria-pressed', selected);
      btn.classList.toggle('mirror', j === a && h === b);
      btn.textContent = names[outcome.pick];
      btn.title =
        short(h) + ' × ' + short(j) + ' · ' + s.opts[outcome.pick] + ' · ' + styles[outcome.kind];
      btn.setAttribute('aria-label', btn.title);
      btn.tabIndex = selected ? 0 : -1;
    }
    if (!pairs.get(index, a, b)) gridCells[0].btn.tabIndex = 0;
    id('kindLegend').replaceChildren(
      ...['joint', 'restore', 'other', 'stable'].map((kind) => {
        const key = leaf(styles[kind] + ' · ' + counts[kind]);
        key.dataset.kind = kind;
        return key;
      }),
    );
    id('nextPair').disabled = !(counts.joint + counts.other);
  }
  function drawCases() {
    const { index, a, b } = state;
    if (samples.length === 1) {
      put('pairEight', scene(index) + ' · ' + T('双头实测', 'Joint runs'));
      put(
        'pairStats',
        T(
          '导出这一手 66 种组合的原始、单独关闭和同时关闭结果。',
          'Export the original, both single-head trials and the joint trial for all 66 pairs.',
        ),
      );
      return;
    }
    const rows = samples.map((s, i) => trials(i, a, b));
    put(
      'pairEight',
      short(a) +
        ' × ' +
        short(b) +
        (inGame
          ? T(' · 两种顺序对照', ' · Both orders')
          : T(' 在 8 条输入上的表现', ' on eight inputs')),
    );
    const count = rows.filter((q) => q.both?.changed).length;
    put(
      'pairStats',
      rows[0].both
        ? inGame
          ? T(
              '两种顺序中有 ' + count + ' 种在同时关闭后改选。点击一行查看相应的选项顺序。',
              'The joint run changes ' + count + ' of 2 picks. Select a row to switch orders.',
            )
          : T(
              '一起关闭后有 ' + count + ' 条输入改选。点击一行切换棋局和候选顺序。',
              'The joint run changes ' + count + ' of 8 picks. Select a row to switch inputs.',
            )
        : T(
            '这对头只提供单独关闭的实测结果。',
            'Only the two single trials are available for this pair.',
          ),
    );
    const keys = ['base', 'first', 'second', 'both'];
    const cols = document.createElement('div');
    cols.append(
      leaf(inGame ? T('选项顺序', 'Order') : T('棋局 / 顺序', 'Board / order')),
      ...keys.map((key) => leaf(tagTrial(key, a, b))),
    );
    const body = id('pairCases');
    body.replaceChildren(cols);
    for (const [i, q] of rows.entries()) {
      const button = document.createElement('button');
      button.dataset.index = i;
      button.setAttribute('aria-pressed', index === i);
      const label = leaf(inGame ? order(i) : scene(i).slice(0, 2) + ' · ' + order(i));
      button.title = scene(i) + ' · ' + order(i);
      button.append(
        label,
        ...keys.map((key) => {
          const r = q[key];
          const val = leaf(r ? samples[i].opts[r.pick] : '—', r?.changed ? 'different' : '');
          if (r) val.title = pct(r.probs[r.pick]);
          return val;
        }),
      );
      button.onclick = () => {
        choose({ index: i, a, b });
        document.querySelector('main').scrollIntoView({ block: 'start' });
      };
      body.append(button);
    }
  }
  function csv() {
    const raw = [
      [
        inGame ? 'moves' : 'board',
        'reordered',
        'layer_1',
        'head_1',
        'layer_2',
        'head_2',
        'A',
        'B',
        'C',
        ...['base', 'first_off', 'second_off', 'both_off'].flatMap((key) =>
          ['A', 'B', 'C', 'pick'].map((n) => key + '_' + n),
        ),
        'both_tv',
        'pattern',
        'search',
      ],
    ];
    for (const { index: i, a, b, kind, tv } of pairs.all) {
      const s = samples[i],
        q = trials(i, a, b);
      raw.push([
        inGame ? s.moves.join(' ') : 1 + Math.floor(i / 2),
        i % 2,
        summary[a].layer,
        summary[a].head,
        summary[b].layer,
        summary[b].head,
        ...s.opts,
        ...[q.base, q.first, q.second, q.both].flatMap((r) => [...r.probs, s.opts[r.pick]]),
        tv,
        kind,
        GomokuSearch.bestOf(results[i]).s,
      ]);
    }
    download(
      raw,
      'gomokulens-pairs-' +
        (inGame ? 'move-' + (samples[0].moves.length + 1) + '-' : '') +
        pairs.all.length +
        '.csv',
    );
  }
  initSelect(selects[0], 'a');
  initSelect(selects[1], 'b');
  initMatrix();
  for (const b of id('trials').children) b.onclick = () => update({ trial: b.dataset.trial });
  if (!inGame)
    for (const b of id('pairExamples').querySelectorAll('button'))
      b.onclick = () => preset(b.dataset.example);
  id('toFirst').onclick = () => openSingle(state.a);
  id('toSecond').onclick = () => openSingle(state.b);
  id('pairsCsv').onclick = csv;
  id('gap').onclick = () => update({ token: maxGap(state.index, state.a, state.b) });
  id('nextPair').onclick = () => {
    const { index, a, b } = state;
    const list = pairs.all
      .filter((r) => r.index === index && r.changed)
      .sort((x, y) => y.tv - x.tv);
    const n = list.findIndex((r) => r.a === Math.min(a, b) && r.b === Math.max(a, b));
    if (list.length) {
      choose(list[(n + 1) % list.length]);
      if (matchMedia('(max-width:875px)').matches)
        id('pairControls').scrollIntoView({ block: 'start' });
    }
  };
  id('pairTokens').onkeydown = (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const token = Math.max(0, Math.min(samples[state.index].ids.length - 1, state.token + d));
    update({ token });
    id('pairTokens').children[token].focus();
  };
  function render(next) {
    const prev = state;
    state = next;
    const { index, a, b, trial, token } = next;
    const changed = prev?.index !== index || prev.a !== a || prev.b !== b;
    const q = trials(index, a, b);
    if (changed) {
      drawCases();
      drawMatrix();
    }
    if (changed || prev.token !== token) {
      drawControls();
      drawAttention();
    }
    if (changed || prev.trial !== trial) drawTrials(q);
    const current = q[trial],
      s = samples[index];
    put('selected', T('落子回放', 'Move replay'));
    put('trialLabel', tagTrial(trial, a, b));
    put('distance', T('概率变化 ', 'Shift ') + pct(current.tv));
    const abs = current.probs.map((p, i) => pct(Math.abs(p - s.probs[i])));
    put(
      'pairFormula',
      T(
        '选中这行与原模型的总变差距离约为 ',
        'Total variation distance from the original for this row is approximately ',
      ) +
        '(' +
        abs.join(' + ') +
        ') ÷ 2 ≈ ' +
        pct(current.tv) +
        T('。各项先用原始精度计算，再四舍五入。', '. Values are rounded for display.'),
    );
    put(
      'verdict',
      trial === 'base' || current.pick === q.base.pick
        ? T('白下 ', 'White ') + s.opts[current.pick]
        : s.opts[q.base.pick] + ' → ' + s.opts[current.pick],
    );
    return current.pick;
  }
  return { render, maxGap, recorded: pairs.get, preset };
}
