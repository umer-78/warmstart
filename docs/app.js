import { $, esc, fail, int, legend, load, num, pct, put, seg, table, usd, xy } from './kit.js';
import { Replay, SemanticCache, Tfidf, TIERS, callCost, dot, keyOf, ttlFor } from './warm-core.js';

const live = (globalThis.fxLive ||= {}), files = Promise.all([load(), load('replay.json')]), BAND = 0.25;
live.sparks = [];
const name = (i) => i.replace(/_/g, ' ').replace(/\?$/, '').replace(/^\w/, (c) => c.toUpperCase()).replace(/\batm\b/gi, 'ATM').replace(/\bpin\b/gi, 'PIN');
live.ready = files.then(([, r]) => {
  const n = r.intents.map(() => 0);
  for (let i = 1; i < r.arrivals.length; i += 3) n[r.questions[r.arrivals[i]][1]]++;
  live.topics = r.intents.map((x, i) => ({ ...x, i, label: name(x.name), asked: n[i] })).sort((a, b) => b.asked - a.asked);
}, () => {});

try {
  const [d, data] = await files, worker = new Worker('cache-worker.js', { type: 'module' }), waiting = new Map();
  let calls = 0, t = 0;
  data.stream = [];
  for (let i = 0; i < data.arrivals.length; i += 3) data.stream.push([(t += data.arrivals[i]) / 10, data.arrivals[i + 1], data.arrivals[i + 2]]);
  worker.onmessage = (e) => { waiting.get(e.data.id)?.(e.data.out); waiting.delete(e.data.id); };
  const run = (msg) => new Promise((ok) => { waiting.set(++calls, ok); worker.postMessage({ id: calls, ...msg }); });
  const settings = { threshold: 0.75, agree: true }, setting = (o = {}) => ({ threshold: settings.threshold, neighbours: settings.agree ? 10 : 1, band: BAND, ...o });

  results(d);
  data.near = await run({ load: { questions: data.questions, intents: data.intents, tiers: data.tiers, stream: data.stream } });

  // ---- the hero: a day of questions, live ----
  const N = data.stream.length, towers = (live.towers = data.intents.map(() => ({ n: 0, heat: 0, hits: 0 })));
  let day, mode = 'full', recent, saved, leaks, last = 0, owed = 0, scan = 0, spoke = 0, told = '';
  const tell = (s) => { told = s; put($('#say'), s); };
  function begin(m = mode) {
    mode = m;
    day = live.day = new Replay(data, setting({ mode }));
    recent = []; saved = leaks = owed = 0;
    for (const w of towers) Object.assign(w, { n: 0, heat: 0, hits: 0 });
    $('#aTrap').setAttribute('aria-pressed', String(mode !== 'full'));
    tell(mode === 'full' ? 'The day starts cold: every question goes to the AI once. Then the busy topics warm up.' : 'Now it remembers the question and forgets who asked. More gets reused, and account answers go to strangers.');
  }
  const cold = (test) => towers.forEach((w, i) => { if (test(data.intents[i])) w.heat = 0; });
  function change(what) {
    if (what === 'prompt') { day.changePrompt(); if (mode === 'full') cold(() => true); tell(mode === 'full' ? 'New prompt. Every old answer is out of reach at once, so the desk goes cold and warms up again.' : 'New prompt, but the memory never noticed. It keeps serving answers written for the old one.'); } else {
      const n = day.changeFees();
      if (mode === 'full') cold((x) => x.fees);
      tell(mode === 'full' ? `New fee list. The ${int(n)} answers that quote a fee are gone. Everything else stays warm.` : 'New fee list, but the memory never noticed. Old prices are still being quoted.');
    }
    spoke = performance.now();
  }
  const count = () => {
    const p = JSON.stringify(`v${day.prompt}`);
    for (const w of towers) w.n = 0;
    for (const [key, part] of day.cache.partitions) if (mode !== 'full' || key.includes(p)) for (const e of part.entries) if (day.cache.live(e)) towers[e.response.intent].n++;
  };
  function advance(k) {
    for (; k > 0 && !day.done; k--) {
      if (day.i === N / 2) change('prompt');
      if (day.i === N * 0.75) change('fees');
      const x = day.step(), hit = x.layer !== 'miss', w = towers[x.intent];
      recent.push(hit); if (recent.length > 300) recent.shift();
      saved += x.full - x.cost; leaks += x.leak;
      w.heat += ((hit ? 1 : 0) - w.heat) * 0.09; w.hits += hit;
      if (live.sparks.length < 40) live.sparks.push([x.intent, x.layer, x.leak]);
      live.shown = x;
    }
  }
  function show() {
    const rate = recent.filter(Boolean).length / Math.max(1, recent.length), x = live.shown;
    put($('#hHit b'), pct(rate, 0)); put($('#hSaved b'), usd(saved, 2)); put($('#hLeak b'), int(leaks));
    $('#hLeak').className = leaks ? 'bad' : 'good';
    if (!x) return;
    const [cls, what] = x.leak ? ['bad', `got customer ${x.served.customer}'s answer`] : { exact: ['ex', 'same words, from memory'], semantic: ['se', 'other words, from memory'], miss: ['mi', 'new, so the AI writes it'] }[x.layer];
    $('#now').innerHTML = `Question ${int(x.i + 1)} of ${int(N)}, customer ${x.customer}: “${esc(x.text.length > 64 ? `${x.text.slice(0, 62)}…` : x.text)}” <b class="${cls}">${what}</b>`;
  }
  begin();
  if (live.steady) { advance(live.steady === true ? 3200 : live.steady); count(); show(); }
  let shownAt = 0;
  requestAnimationFrame(function frame(now) {
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0.016;
    last = now;
    if (!document.hidden && scrollY < innerHeight * 1.5 && !live.hold) {
      owed += dt * Math.min(150, 14 + day.i * 0.12);
      if (!day.done) { advance(Math.floor(owed)); owed %= 1; if ((scan += dt) > 0.25) { scan = 0; count(); } if (now - shownAt > 700) { shownAt = now; show(); } } else if (!live.over) {
        live.over = true; count(); show();
        tell(mode === 'full' ? `The day is over. It answered ${pct((day.cache.stats.exact + day.cache.stats.semantic) / N)} from memory, saved ${usd(saved, 2)} and leaked nothing.` : `The day is over. ${int(leaks)} answers about someone's account went to someone else.`);
      }
      if (now - spoke > 9000 && !day.done && mode === 'full' && told.startsWith('New')) tell(told.includes('prompt') ? 'Warm again within the hour, because the busy topics come round so often.' : 'Fee answers are written afresh as people ask.');
    }
    requestAnimationFrame(frame);
  });
  const again = (m) => { live.over = false; begin(m); };
  $('#aPrompt').onclick = () => { if (day.done) again(); change('prompt'); };
  $('#aFees').onclick = () => { if (day.done) again(); change('fees'); };
  $('#aTrap').onclick = () => again(mode === 'full' ? 'question' : 'full');
  $('#aAgain').onclick = () => again();
  live.topic = (i) => {
    const x = data.intents[i], w = towers[i];
    tell(`${name(x.name)}: ${int(w.n)} answer${w.n === 1 ? '' : 's'} in memory, reused ${int(w.hits)} time${w.hits === 1 ? '' : 's'}. ${x.personal ? 'It depends on the account, so each customer needs their own.' : 'One answer fits everybody.'}`);
  };

  // ---- the desk: three made-up customers ----
  const PEOPLE = { Sana: 'standard', Omar: 'standard', Lena: 'premium' }, FULL = usd(callCost('How do I top up my card?', false) * 1000, 2);
  const model = new Tfidf(data.questions.map((q) => q[0])), vecs = new Map(), vec = (s) => { if (!vecs.has(s)) vecs.set(s, model.encode(s)); return vecs.get(s); };
  let desk, me = 'Sana', prompt = 1, fees = 1, only = false;
  const keyFor = (tier, scope) => (only ? keyOf({ model: 'm' }) : keyOf({ model: 'm', temperature: 0.2, tools: ['lookup_account'], tier, prompt: `v${prompt}`, scope }));
  function open() {
    desk = new SemanticCache({ threshold: settings.threshold, neighbours: 10, band: BAND, clock: () => 0 });
    prompt = fees = 1;
    for (const [, q, customer] of data.stream.slice(0, 400)) {
      const [text, which] = data.questions[q], x = data.intents[which];
      desk.store(keyFor(TIERS[data.tiers[customer]], x.personal ? `customer:${customer}` : 'shared'), text, { answerId: `${which}/${x.personal ? customer : 'all'}`, which, who: x.personal ? `customer ${customer}` : null, prompt, fees }, ttlFor(text, x.personal), { tags: x.fees ? ['fees'] : [] });
    }
  }
  const topicOf = (text) => { const v = vec(text); let best = -1, s = 0.3; data.questions.forEach(([q], i) => { const x = dot(v, vec(q)); if (x > s) { s = x; best = i; } }); return best < 0 ? null : data.questions[best][1]; };
  function ask(text, note = '') {
    text = text.trim();
    if (!text) return;
    const which = topicOf(text), x = data.intents[which] || { name: 'something_else', personal: false, fees: false }, tier = PEOPLE[me], key = keyFor(tier, x.personal ? `customer:${me}` : 'shared'), v = vec(text);
    const f = desk.lookup(key, text, { look: (es) => es.map((e) => dot(v, vec(e.text))) }), hit = f.layer !== 'miss';
    let r = f.entry?.response;
    if (!hit) { r = { answerId: `${which ?? text}/${x.personal ? me : 'all'}/${prompt}/${fees}`, which, who: x.personal ? me : null, prompt, fees }; desk.store(key, text, r, ttlFor(text, x.personal), { tags: x.fees ? ['fees'] : [] }); }
    const leak = hit && r.who && r.who !== me, stale = hit && (r.prompt !== prompt || (x.fees && r.fees !== fees)), wrong = hit && r.which !== which, cls = leak ? 'leak' : f.layer;
    const head = leak ? `${me} just got ${r.who}'s account answer` : { exact: 'Same words, so it reuses the answer', semantic: 'Other words, same question', miss: f.disagreed ? 'Too close to call, so it asks the AI' : 'New here, so the AI writes it' }[f.layer];
    const body = leak ? 'The question matched, and nothing else was checked.' : stale ? `That answer was written ${r.prompt !== prompt ? 'under the old prompt' : 'before the fees changed'}, and it was served anyway.` : wrong ? 'It served the answer to a different topic. Raise the bar in the next section.' : hit ? 'No AI call: no cost and no wait.' : f.disagreed ? 'Its closest matches were given different answers, so guessing is not safe.' : `One AI call, about ${usd(callCost(text, x.personal), 4)}. The next person to ask ${x.personal ? `about ${me}'s account` : 'this'} gets it from memory.`;
    const s = Math.max(0, f.similarity), tags = only ? ['the question', ['tier', 'off'], ['prompt', 'off'], ['whose account', 'off']] : ['this AI model', `${tier} customer`, `prompt ${prompt}`, [x.personal ? `only ${me}` : 'shared by everyone', 'me']];
    $('#verdict').className = `verdict ${cls}`;
    $('#verdict').innerHTML = `${note ? `<p class="small muted">${esc(note)}</p>` : ''}<strong>${esc(head)}</strong><p>${esc(body)}</p>` +
      (f.nearest ? `<div class="meter"><span>Closest question it could reuse: “${esc(f.nearest.text)}”</span><div class="tr"><i style="width:${(100 * s).toFixed(1)}%"></i><u style="left:${100 * settings.threshold}%"></u></div><span>${pct(s, 0)} alike. The bar is ${pct(settings.threshold, 0)}.${f.disagreed ? ` Also close, with another answer: “${esc(f.rivals.find(([e]) => e.response.answerId !== f.nearest.response.answerId)[0].text)}”` : ''}</span></div>` : `<p class="small">Nothing stored under this key yet, so there is nothing to reuse${x.personal && !only ? `. Other customers' answers on this topic are not even looked at` : ''}.</p>`) +
      `<p class="small">Topic: ${esc(name(x.name))}. ${x.personal ? 'The answer comes from the customer’s own account.' : 'The answer is the same for everyone.'}</p><div class="keyrow"><b>Must match:</b>${tags.map((g) => (Array.isArray(g) ? `<span class="${g[1]}">${esc(g[0])}</span>` : `<span>${esc(g)}</span>`)).join('')}</div>`;
    $('#log').insertAdjacentHTML('afterbegin', `<li class="${cls}"><b>${me}</b><span>${esc(text)}</span><em>${leak ? 'leaked' : hit ? 'from memory' : 'asked the AI'}</em></li>`);
    while ($('#log').children.length > 6) $('#log').lastChild.remove();
    return cls;
  }
  const pickMe = (who) => { me = who; $('#who').querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === who))); };
  const trap = (on) => { only = on; $('#kTrap').setAttribute('aria-pressed', String(on)); open(); };
  open();
  seg($('#who'), Object.entries(PEOPLE).map(([n, tier]) => [n, tier === 'premium' ? `${n}, premium` : n]), me, (v) => { me = v; });
  const TRY = ['Why was my transfer declined?', 'My transfer was declined, why?', 'Is there a fee for exchanging currencies?', 'Do you charge a fee for exchanging currencies?', 'Where can I reset my passcode?', 'What is the best pizza in town?'];
  $('#chips').innerHTML = TRY.map((q) => `<button type="button">${esc(q)}</button>`).join('');
  $('#chips').onclick = (e) => { const b = e.target.closest('button'); if (b) { $('#q').value = b.textContent; ask(b.textContent); } };
  $('#askForm').onsubmit = (e) => { e.preventDefault(); ask($('#q').value); };
  $('#kPrompt').onclick = () => { prompt++; ask($('#q').value, `The prompt is now version ${prompt}. ${me} asks again.`); };
  $('#kFees').onclick = () => { fees++; if (!only) desk.invalidate('fees'); ask($('#q').value, `The fee list just changed. ${me} asks again.`); };
  $('#kTrap').onclick = () => { trap(!only); ask($('#q').value, only ? 'It now remembers the question and nothing else.' : 'The full key is back.'); };
  $('#leak').onclick = async () => {
    const q = 'Why was my transfer declined?', wait = (ms) => new Promise((ok) => setTimeout(ok, live.steady ? 0 : ms));
    $('#leak').disabled = true; $('#q').value = q;
    trap(true); pickMe('Sana'); ask(q, 'Step 1. The key is the question only. Sana asks why a transfer failed.');
    await wait(3200); pickMe('Omar'); ask(q, 'Step 2. Omar types the same words.');
    await wait(4200); trap(false); pickMe('Sana'); ask(q, 'Step 3. The full key is back. Sana asks.');
    await wait(3200); pickMe('Omar'); ask(q, 'Step 4. Omar asks, and gets an answer of their own.');
    $('#leak').disabled = false;
  };
  ask($('#q').value);
  $('#log').innerHTML = '';

  // ---- how alike is alike enough: every setting is a whole day replayed ----
  const curves = { yes: new Map(), no: new Map() }, GRID = [50, 55, 60, 65, 70, 75, 80, 85, 90];
  const wrongRate = (s) => (s.semantic ? s.wrong / s.semantic : 0);
  function plot() {
    const pts = (m) => [...m].sort((a, b) => a[0] - b[0]).map(([x, y]) => ({ x, y })), series = [{ name: 'Nearest match wins', color: 'var(--cold)', points: pts(curves.no) }, { name: 'Refuse when matches disagree', color: 'var(--semantic)', width: 3, points: pts(curves.yes) }];
    if (!curves.yes.size) return;
    xy($('#curve'), { label: 'Share of reworded matches that were wrong, for each bar', height: 250, series, vline: { x: 100 * settings.threshold, label: 'your bar' }, hline: { y: 0.01, label: '1% limit' }, x: { min: 50, max: 90, fmt: (v) => `${v}%`, label: 'how alike two questions must be' }, y: { min: 0, max: 0.07, fmt: (v) => `${Math.round(100 * v)}%`, label: 'wrong' } });
    legend($('#curveKey'), series);
  }
  let turn = 0;
  async function measure() {
    const mine = ++turn;
    put($('#floorV'), pct(settings.threshold, 0));
    plot();
    const s = await run({ setting: setting() });
    if (mine !== turn) return;
    curves[settings.agree ? 'yes' : 'no'].set(Math.round(100 * settings.threshold), wrongRate(s));
    const bad = wrongRate(s) > 0.01;
    $('#sOut').innerHTML = `<div><b>${pct((s.exact + s.semantic) / s.n)}</b>answered from memory</div><div class="${bad ? 'bad' : 'good'}"><b>${int(s.wrong)} of ${int(s.semantic)}</b>reworded matches were wrong${bad ? ', over the 1% limit' : ''}</div><div><b>${usd(s.costPrefix / 10, 2)}</b>per 1,000 questions, not ${usd(6.72, 2)}</div><div class="good"><b>${int(s.leaks)}</b>leaked to another customer</div>`;
    $('#day').innerHTML = s.series.map((w) => `<i style="--e:${(100 * w.exact / w.n / 0.6).toFixed(1)}%;--s:${(100 * w.semantic / w.n / 0.6).toFixed(1)}%"></i>`).join('') + '<span style="left:50%">new prompt</span><span style="left:75%">new fees</span>';
    $('#day').setAttribute('aria-label', `Share of each 250 questions answered from memory. It starts near ${pct((s.series[0].exact + s.series[0].semantic) / 250, 0)}, reaches ${pct(Math.max(...s.series.map((w) => (w.exact + w.semantic) / w.n)), 0)}, and drops when the prompt changes half way.`);
    const seen = new Map();
    for (const x of s.mistakes) { const k = `${x.text}|${x.servedFor}`; if (!seen.has(k)) seen.set(k, { ...x, times: 0 }); seen.get(k).times++; }
    $('#wrongs').innerHTML = [...seen.values()].sort((a, b) => b.times - a.times).slice(0, 5).map((x) => `<li><div>“${esc(x.text)}”<small>${esc(name(data.intents[x.intent].name))}</small></div><div>got the answer to “${esc(x.servedFor)}”<small class="got">${esc(name(data.intents[x.served.intent].name))}, ${x.times === 1 ? 'once' : `${x.times} times`}</small></div></li>`).join('') || '<li><div>None at this setting.</div></li>';
    plot();
  }
  $('#floor').oninput = () => { settings.threshold = Number($('#floor').value) / 100; desk.threshold = settings.threshold; measure(); };
  $('#agree').onchange = () => { settings.agree = $('#agree').checked; desk.neighbours = settings.agree ? 10 : 1; measure(); };
  await measure();
  for (const g of GRID) for (const [k, neighbours] of [['yes', 10], ['no', 1]]) if (!curves[k].has(g)) { curves[k].set(g, wrongRate(await run({ setting: { threshold: g / 100, neighbours, band: BAND } }))); plot(); }
} catch (err) { fail(err); }

// ---- recorded results ----
function results(d) {
  const best = d.embedders[d.summary.best], s = best.replay, v = d.summary.variants, a = d.summary.assumptions, none = s.latency_s['no cache'];
  const row = (label, r, note = {}) => ({ label, hit: r ? pct(r.hit_rate) : '0%', wrong: r ? `${r.wrong_semantic} of ${int(r.semantic_hits)}` : '–', leaks: r ? int(r.leaks) : '–', stale: r ? int(r.stale) : '–', cost: usd(r ? r.cost_per_1000['this cache + prefix cache'] : note.none, 2), slow: `${num((r ? r.latency_s.cache : none).p95, 1)} s`, ...note });
  table($('#variants'), [{ key: 'label', label: '' }, { key: 'hit', label: 'From memory', num: true }, { key: 'wrong', label: 'Wrong', num: true }, { key: 'leaks', label: 'Leaked', num: true }, { key: 'stale', label: 'Out of date', num: true }, { key: 'cost', label: 'Per 1,000', num: true }, { key: 'slow', label: 'Slowest 5%', num: true }],
    [row('No memory at all', null, { none: s.cost_per_1000['no cache'] }), row("The AI provider's own prompt cache", null, { none: s.cost_per_1000['provider prefix cache'] }), row('Same words only', v['exact layer only']), row('Warmstart', s, { on: true }), row('Without the disagreement check', v['similarity floor, no agreement check']), row('The classic mistake: question only', v['keyed on the question alone'], { trap: true })], { hl: (r) => r.on, cls: (r) => (r.trap ? 'trap' : '') });
  const h = best.held_out, w = h.without_agreement;
  put($('#agreeSay'), `On 3,080 questions it had never seen, taking the nearest match was wrong ${pct(w.wrong_rate, 1)} of the time. Refusing when the close matches disagree cut that to ${pct(h.wrong_rate, 1)}, and it still answered ${pct(h.coverage, 0)} of them.`);
  const NAMES = { 'bge-small': 'bge-small, the one it uses', minilm: 'MiniLM', tfidf: 'Word matching' };
  table($('#held'), [{ key: 'n', label: 'How it compares' }, { key: 'c', label: 'Answered', num: true }, { key: 'w', label: 'Wrong', num: true }], Object.entries(d.embedders).map(([k, e]) => ({ n: NAMES[k], c: pct(e.held_out.coverage), w: pct(e.held_out.wrong_rate, 2) })), { hl: (r) => r.n.includes('uses') });
  $('#pairs').innerHTML = d.examples.slice(0, 6).map((p) => `<li>“${esc(p.question)}”<small>reused the answer to “${esc(p.served_for)}”</small></li>`).join('');
  const x = d.summary.wrong_examples[0];
  $('#real').innerHTML = [`The questions are real: ${int(d.queries)} arrivals drawn from Banking77, labelled by topic. Who asks and when is made up, from 500 customers on three levels.`,
    'The cache is real and runs in this page, ported from the Python and checked against it. Here it compares questions by their words. The recorded results use a small sentence model that is too big to download for a demo.',
    'No AI writes answers here. An answer is a label for its topic, customer, prompt and fee list, which is how a wrong, leaked or old one is caught.',
    `Cost and waiting are assumptions: $${a.price_per_million.input} and $${a.price_per_million.output} per million tokens in and out, a ${int(a.system_tokens)} token prompt, replies in ${a.llm_latency_s.median} s, or ${a.llm_latency_s.p95} s for the slowest 5%.`,
    `The ${s.wrong_semantic} wrong answers in the recorded run are one question, “${esc(x.question)}”. It got the answer to “${esc(d.summary.wrong_examples[1].served_for)}”, which is arguably right, but the label says otherwise.`].map((l) => `<li>${l}</li>`).join('');
}
