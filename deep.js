// A position is a validated prefix ending on Black's move. Never reuse the tutorial's scores.
const GomokuDeep = (() => {
  'use strict';
  const params = new URLSearchParams(location.search);
  const fromGame = params.has('game');
  const active = fromGame || params.has('position');
  const en = params.get('lang') === 'en';
  const T = (zh, eng) => (en ? eng : zh);
  const same = (x, y) =>
    Array.isArray(x) && Array.isArray(y) && x.length === y.length && x.every((v, i) => y[i] === v);
  const local = location.hostname === '127.0.0.1' && location.protocol === 'http:';
  const lengths = { atlas: 448, pairs: 66, sweep: 42 };
  function carry(url) {
    if (active) {
      const field = fromGame ? 'game' : 'position';
      url.searchParams.set(field, params.get(field));
    }
    return url;
  }
  function softmax(x) {
    const m = Math.max(...x);
    const scores = x.map((y) => Math.exp(y - m));
    const sum = scores.reduce((s, t) => s + t, 0);
    return scores.map((t) => t / sum);
  }
  function readSample(ply) {
    return new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = './deep-' + ply + '.js';
      el.onload = () => {
        try {
          resolve(GomokuDeepSamples);
        } catch (e) {
          reject(e);
        }
      };
      el.onerror = () => reject(Error('sample'));
      document.head.append(el);
    });
  }
  async function load(type) {
    const bar = document.createElement('div');
    bar.className = 'deep-bar';
    const note = document.createElement('span');
    note.setAttribute('role', 'status');
    const abort = document.createElement('button');
    const progress = document.createElement('progress');
    progress.setAttribute('aria-label', T('计算进度', 'Computation progress'));
    const back = document.createElement('a');
    back.textContent = T('← 返回对弈', '← Play');
    back.href = './play.html' + (en ? '?lang=en' : '');
    abort.textContent = T('停止', 'Stop');
    const controller = new AbortController();
    abort.onclick = () => controller.abort();
    bar.append(back, note, progress, abort);
    document.querySelector('header').after(bar);
    document.body.classList.add('deep-loading');
    note.textContent = fromGame
      ? T('正在加载本手实测记录…', 'Loading recorded trials…')
      : T('正在计算当前棋局…', 'Computing this position…');
    abort.hidden = fromGame;
    async function post(endpoint, body) {
      for (let attempt = 0; attempt < 8; attempt++) {
        const resp = await fetch('/api/' + endpoint, {
          method: 'POST',
          mode: 'same-origin',
          redirect: 'error',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(150000)]),
        });
        if (resp.ok) return resp.json();
        if (resp.status !== 429) throw Error('inference');
        await new Promise((r) => setTimeout(r, 500));
      }
      throw Error('busy');
    }
    async function compute(moves) {
      if (!local) throw Error('local');
      const orig = GomokuLab.shortlist(moves);
      const parts = type === 'atlas' ? ['atlas', 'pairs'] : type === 'sweep' ? ['sweep'] : [];
      const records = [];
      progress.max = 2 * (1 + parts.reduce((sum, key) => sum + lengths[key], 0));
      progress.value = 0;
      for (const opts of [orig, [orig[1], orig[2], orig[0]]]) {
        const sample = await post('probe', {
          moves,
          opts,
          qkv: type === 'qkv',
          ...(type === 'atlas' ? { trace: [210, 211] } : {}),
        });
        if (!same(sample.moves, moves) || !same(sample.opts, opts)) throw Error('position');
        if (type === 'atlas' && !sample.trace) throw Error('model');
        const record = { sample };
        progress.value++;
        for (const part of parts) {
          const logits = [],
            outputs = [];
          const common = { ids: sample.ids, opts };
          for (let start = 0; start < lengths[part]; start += 32) {
            note.textContent =
              T(
                '第 ' + (moves.length + 1) + ' 手 · 实测进度 ',
                'Move ' + (moves.length + 1) + ' · Measured ',
              ) +
              progress.value +
              ' / ' +
              progress.max;
            const chunk = await post('scan', { moves, opts, part, start });
            if (
              chunk.start !== start ||
              chunk.part !== part ||
              !same(chunk.ids, sample.ids) ||
              !same(chunk.opts, opts) ||
              chunk.logits.length !== Math.min(32, lengths[part] - start)
            )
              throw Error('chunk');
            logits.push(...chunk.logits);
            if (part === 'sweep') outputs.push(...chunk.output);
            progress.value += chunk.logits.length;
          }
          if (part === 'sweep') {
            record.sweep = { ...common };
            for (let i = 0; i < 2; i++) {
              const sliced = logits.slice(i * 21, i * 21 + 21);
              record.sweep['h' + (i + 3)] = {
                logits: sliced,
                probs: sliced.map(softmax),
                output: outputs[21 * i],
              };
            }
          } else {
            record[part] = { ...common, logits };
            if (part === 'atlas') record.atlas.attention = sample.trace.attention;
          }
        }
        records.push(record);
      }
      return records;
    }
    try {
      if (fromGame && params.has('position')) throw Error('source');
      let items, ply;
      if (fromGame) {
        ply = Number(params.get('game'));
        if (!Number.isInteger(ply) || ply < 2 || ply > 14 || ply % 2) throw Error('turn');
        items = await readSample(ply);
        const tab =
          type === 'qkv' ? 'qkv' : type === 'sweep' || params.has('pair') ? 'effect' : 'heads';
        back.href = './play.html?game=1&at=' + ply + '&tab=' + tab + (en ? '&lang=en' : '');
      } else {
        if (params.get('position').length > 1024) throw Error('position');
        const moves = GomokuLab.parse(params.get('position'));
        GomokuLab.boardFor(moves);
        ply = moves.length + 1;
        items = await compute(moves);
      }
      if (!Array.isArray(items) || items.length !== 2) throw Error('samples');
      const base = items[0].sample;
      const opts = GomokuLab.shortlist(base.moves);
      if (
        !same(opts, base.opts) ||
        base.moves.length !== ply - 1 ||
        !same(base.moves, items[1].sample.moves) ||
        !same([opts[1], opts[2], opts[0]], items[1].sample.opts)
      )
        throw Error('mismatch');
      if (!fromGame) {
        back.href =
          './play.html?moves=' + base.moves.join(',') + '&pause=1' + (en ? '&lang=en' : '');
        if (window.opener === null) back.textContent = T('← 查看落子前棋盘', '← Board before move');
      }
      progress.remove();
      abort.remove();
      note.textContent =
        T('第 ' + ply + ' 手 · 白棋落子前', 'Move ' + ply + ' · Before White plays') +
        '　·　' +
        (fromGame ? T('实测复盘', 'Recorded game') : T('本机实算', 'Local inference')) +
        '　·　' +
        opts.join(' / ');
      document.body.classList.remove('deep-loading');
      document.body.classList.add('deep-ready');
      return items;
    } catch (err) {
      progress.remove();
      abort.remove();
      note.textContent = controller.signal.aborted
        ? T('已停止，当前棋谱不受影响。', 'Stopped. Your game is unchanged.')
        : err.message === 'local'
          ? T(
              '请在本机 Qwen 服务中打开自己的棋局。',
              'Open your own position in the local Qwen service.',
            )
          : fromGame
            ? T(
                '未能读取本手，请返回复盘重新选择白棋应手。',
                'Could not load this turn. Choose a White move in the replay.',
              )
            : T(
                '本手推理未完成。请检查模型和棋谱，或等其他推理结束后重试。',
                'Could not complete this trial. Check the model and moves, or retry when idle.',
              );
      const retry = document.createElement('button');
      retry.textContent = T('重新加载', 'Retry');
      retry.onclick = () => location.reload();
      bar.append(retry);
      return null;
    }
  }
  return { load, carry, active, fromGame };
})();
