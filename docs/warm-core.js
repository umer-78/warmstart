// A JavaScript port of warmstart/cache.py, embed.py's TF-IDF, support.py's prices and replay.py's rows, so
// the page runs the real cache. tests/test_browser_cache.py feeds the same questions to both.
export const HOUR = 3600, DAY = 86400;
const TIME_SENSITIVE = /(?<![\p{L}\p{N}_])(today|tonight|now|right now|currently|yesterday|this morning|pending|still)(?![\p{L}\p{N}_])/iu;

/** What the exact layer compares: case, punctuation and spacing do not matter. */
export const normalize = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}_\s]/gu, ' ').replace(/\s+/g, ' ').trim();
/** Everything besides the question that changes the right answer. */
export const keyOf = (k) => JSON.stringify([k.model, +(k.temperature ?? 1).toFixed(2), k.tools ?? [], k.tier ?? 'standard', k.prompt ?? '', k.scope ?? 'shared']);
export const ttlFor = (text, personal) => (personal || TIME_SENSITIVE.test(text) ? HOUR : DAY);

// ---- the embedder: words, word pairs and 3 to 5 letter pieces, weighted by how rare they are ----
export function wordGrams(text) {
  const words = text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
  return [...words, ...words.slice(1).map((w, i) => `${words[i]} ${w}`)];
}
export function letterGrams(text) {
  const out = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const w = [' ', ...word, ' '];
    for (let n = 3; n <= 5; n++) {
      out.push(w.slice(0, n).join(''));
      if (w.length <= n) break;                        // a word this short is counted once
      for (let i = 1; i + n <= w.length; i++) out.push(w.slice(i, i + n).join(''));
    }
  }
  return out;
}
const count = (grams) => { const c = new Map(); for (const g of grams) c.set(g, (c.get(g) || 0) + 1); return c; };

export class Tfidf {
  constructor(corpus, minDf = 2) {
    this.parts = [wordGrams, letterGrams].map((split) => {
      const df = new Map(), idf = new Map();
      for (const text of corpus) for (const g of new Set(split(text))) df.set(g, (df.get(g) || 0) + 1);
      for (const [g, n] of df) if (n >= minDf) idf.set(g, Math.log((1 + corpus.length) / (1 + n)) + 1);
      return { split, idf };
    });
  }
  /** A sparse unit vector: Map of piece to weight. */
  encode(text) {
    const out = new Map(), halves = this.parts.map(({ split, idf }) => {
      const v = []; let ss = 0;
      for (const [g, n] of count(split(text))) if (idf.has(g)) { const x = (1 + Math.log(n)) * idf.get(g); v.push([g, x]); ss += x * x; }
      return { v, norm: Math.sqrt(ss) };
    }), total = Math.sqrt(halves.filter((h) => h.norm).length) || 1;
    halves.forEach((h, part) => { for (const [g, x] of h.v) out.set(`${part}${g}`, x / h.norm / total); });
    return out;
  }
}
export function dot(a, b) {
  let s = 0;
  if (a.size > b.size) [a, b] = [b, a];
  for (const [g, x] of a) { const y = b.get(g); if (y) s += x * y; }
  return s;
}
/** Every pair of texts at least `floor` alike, most alike first: near[i] = [[j, similarity], ...]. */
export function pairs(vectors, floor = 0.2) {
  const postings = new Map();
  vectors.forEach((v, i) => { for (const [g, x] of v) { let p = postings.get(g); if (!p) postings.set(g, (p = [[], []])); p[0].push(i); p[1].push(x); } });
  const acc = new Float64Array(vectors.length);
  return vectors.map((v) => {
    acc.fill(0);
    for (const [g, x] of v) { const [ids, xs] = postings.get(g); for (let k = 0; k < ids.length; k++) acc[ids[k]] += x * xs[k]; }
    const row = [];
    for (let j = 0; j < acc.length; j++) if (acc[j] >= floor) row.push([j, acc[j]]);
    return row.sort((a, b) => b[1] - a[1]);
  });
}

// ---- the cache ----
export const sameAnswer = (a, b) => a.answerId === b.answerId;
export class SemanticCache {
  constructor({ threshold = 0.9, clock = () => Date.now() / 1000, nearMiss = 0.03, neighbours = 10, band = 0.08, same = sameAnswer } = {}) {
    Object.assign(this, { threshold, clock, nearMiss, neighbours, band, same, partitions: new Map(), stats: { exact: 0, semantic: 0, miss: 0, disagreed: 0, stored: 0, invalidated: 0 } });
  }
  part(key) { let p = this.partitions.get(key); if (!p) this.partitions.set(key, (p = { entries: [], exact: new Map(), byText: new Map() })); return p; }
  live(e, now = this.clock()) { return e.alive && e.expires > now; }
  /** `look(entries)` gives the similarity of the question to each entry; `near` is the quick way when
      similarities are already known: the question's [text id, similarity] list, most alike first. */
  lookup(key, text, { look, near } = {}) {
    const now = this.clock(), part = this.partitions.get(key), miss = (more) => { this.stats.miss++; return { layer: 'miss', entry: null, similarity: 0, nearest: null, disagreed: false, rivals: [], ...more }; };
    if (!part?.entries.length) return miss();
    const exact = part.exact.get(normalize(text));
    if (exact && this.live(exact, now)) { exact.hits++; this.stats.exact++; return { layer: 'exact', entry: exact, similarity: 1, nearest: exact, disagreed: false, rivals: [] }; }
    let close = [];
    if (near) {
      for (const [id, sim] of near) {
        for (const e of part.byText.get(id) || []) if (this.live(e, now)) close.push([e, sim]);
        if (close.length >= this.neighbours) break;
      }
    } else {
      const sims = look(part.entries);
      close = part.entries.map((e, i) => [e, sims[i]]).filter(([e]) => this.live(e, now)).sort((a, b) => b[1] - a[1]);
    }
    if (!close.length) return miss();
    const [nearest, similarity] = close[0], rivals = close.slice(1, this.neighbours).filter(([, s]) => s >= similarity - this.band);
    if (similarity >= this.threshold && this.threshold !== Infinity) {
      if (rivals.every(([e]) => this.same(e.response, nearest.response))) { nearest.hits++; this.stats.semantic++; return { layer: 'semantic', entry: nearest, similarity, nearest, disagreed: false, rivals }; }
      this.stats.disagreed++;
      return miss({ similarity, nearest, disagreed: true, rivals });
    }
    return miss({ similarity, nearest, rivals });
  }
  store(key, text, response, ttl, { tags = [], id = null, vector = null } = {}) {
    const now = this.clock(), part = this.part(key), e = { text, response, created: now, expires: now + ttl, tags, id, vector, key, hits: 0, alive: true };
    part.entries.push(e);
    part.exact.set(normalize(text), e);
    if (id != null) { if (part.byText.has(id)) part.byText.get(id).push(e); else part.byText.set(id, [e]); }
    this.stats.stored++;
    return e;
  }
  /** Retire every entry carrying a tag, such as "fees" when the prices change. */
  invalidate(tag) {
    let n = 0;
    for (const p of this.partitions.values()) for (const e of p.entries) if (e.alive && e.tags.includes(tag)) { e.alive = false; n++; }
    this.stats.invalidated += n;
    return n;
  }
}

// ---- the assistant behind it: assumed prices, the same ones the Python replay uses ----
export const PRICE = { input: 3, output: 15 }, SYSTEM_TOKENS = 1200, PREFIX_READ = 0.1, LOOKUP_TOKENS = 150, ANSWER_TOKENS = { general: 170, personal: 220 };
/** Rounds halves to even, as Python does. */
const round = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };
export const tokens = (text) => Math.max(1, round(text.split(/\s+/).filter(Boolean).length * 1.3));
export function callCost(question, personal, prefixCache = false) {
  const prompt = SYSTEM_TOKENS * (prefixCache ? PREFIX_READ : 1) + tokens(question) + (personal ? LOOKUP_TOKENS : 0);
  return (prompt * PRICE.input + ANSWER_TOKENS[personal ? 'personal' : 'general'] * PRICE.output) / 1e6;
}

// ---- the replay: one question at a time, so a visitor can change the prompt or the fees whenever they like ----
export const TIERS = ['standard', 'plus', 'premium'];
export class Replay {
  /** data: { questions: [[text, intent]], intents: [{ name, personal, fees }], stream: [[t, question, customer]], tiers: [tier per customer], near } */
  constructor(data, { threshold = 0.8, neighbours = 10, band = 0.25, semantic = true, mode = 'full' } = {}) {
    Object.assign(this, { data, mode, i: 0, t: 0, prompt: 1, policy: 1, floor: threshold });
    this.cache = new SemanticCache({ threshold: semantic ? threshold : Infinity, neighbours: mode === 'full' ? neighbours : 1, band, clock: () => this.t });
  }
  get done() { return this.i >= this.data.stream.length; }
  changePrompt() { this.prompt++; }
  changeFees() { this.policy++; return this.mode === 'full' ? this.cache.invalidate('fees') : 0; }
  key(intent, customer) {
    const base = { model: 'frontier-model', temperature: this.mode === 'full' ? 0.2 : 1 };
    return keyOf(this.mode === 'full' ? { ...base, tools: ['lookup_account', 'open_ticket'], tier: TIERS[this.data.tiers[customer]], prompt: `v${this.prompt}`, scope: intent.personal ? `customer:${customer}` : 'shared' } : base);
  }
  step() {
    const { questions, intents, stream, near } = this.data, [t, q, customer] = stream[this.i], [text, which] = questions[q], intent = intents[which], { personal, fees } = intent;
    this.t = t;
    const key = this.key(intent, customer), found = this.cache.lookup(key, text, { near: near[q] }), hit = found.layer !== 'miss';
    let served = found.entry?.response;
    if (!hit) {
      served = { answerId: `${which}/${personal ? customer : 'all'}/${this.prompt}/${this.policy}`, intent: which, customer: personal ? customer : null, prompt: this.prompt, policy: this.policy };
      this.cache.store(key, text, served, ttlFor(text, personal), { tags: fees ? ['fees'] : [], id: q });
    }
    return { i: this.i++, t, q, text, intent: which, customer, personal, layer: found.layer, similarity: found.similarity, nearest: found.nearest, servedFor: found.entry?.text ?? null, disagreed: found.disagreed, served,
      wrong: hit && served.intent !== which, leak: hit && served.customer != null && served.customer !== customer, stale: hit && (served.prompt !== this.prompt || (fees && served.policy !== this.policy)),
      full: callCost(text, personal), cost: hit ? 0 : callCost(text, personal), costPrefix: hit ? 0 : callCost(text, personal, true) };
  }
}
/** The whole day at once, with the prompt changing half way and the fees at three quarters. */
export function replayAll(data, setting, { promptAt = 0.5, feesAt = 0.75, each } = {}) {
  const r = new Replay(data, setting), n = data.stream.length, s = { n, exact: 0, semantic: 0, wrong: 0, wrongExact: 0, leaks: 0, stale: 0, disagreed: 0, full: 0, cost: 0, costPrefix: 0, series: [], mistakes: [] };
  let win = null;
  while (!r.done) {
    if (r.i === Math.trunc(n * promptAt)) r.changePrompt();
    if (r.i === Math.trunc(n * feesAt)) r.changeFees();
    if (r.i % 250 === 0) s.series.push((win = { at: r.i, exact: 0, semantic: 0, n: 0 }));
    const x = r.step();
    win.n++; win.t = x.t;
    if (x.layer !== 'miss') { s[x.layer]++; win[x.layer]++; }
    if (x.wrong) { if (x.layer === 'semantic') s.wrong++; else s.wrongExact++; if (x.layer === 'semantic') s.mistakes.push(x); }
    s.leaks += x.leak; s.stale += x.stale; s.disagreed += x.disagreed; s.full += x.full; s.cost += x.cost; s.costPrefix += x.costPrefix;
    each?.(x);
  }
  return s;
}
