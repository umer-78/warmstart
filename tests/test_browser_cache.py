"""The live page runs a JavaScript port of the cache (docs/warm-core.js). These tests give both the same
questions and expect the same similarities, the same answers served and the same bill."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from warmstart import data, support
from warmstart.cache import normalize, ttl_for
from warmstart.embed import TfidfEmbedder
from warmstart.replay import Query, Setting, Shape, replay, summary

DOCS = Path(__file__).resolve().parents[1] / "docs"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")
PAGE = json.loads((DOCS / "replay.json").read_text())


def port(script, payload):
    code = (f"import * as port from {json.dumps((DOCS / 'warm-core.js').as_uri())};\nimport fs from 'node:fs';\n"
            f"const input = JSON.parse(fs.readFileSync(0, 'utf8'));\nconsole.log(JSON.stringify((() => {{ {script} }})()));")
    out = subprocess.run([NODE, "--input-type=module", "-e", code], input=json.dumps(payload), capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout)


def arrivals():
    t, a = 0, PAGE["arrivals"]
    for i in range(0, len(a), 3):
        t += a[i]
        yield t / 10, a[i + 1], a[i + 2]


ALL = list(arrivals())


def test_words_are_cleaned_and_priced_alike():
    texts = [q for q, _ in PAGE["questions"][::7]] + ["", "  WHY?!  is my café_card -- late… ", "It's still pending", "Do it nowadays", "£5 fee; right now?"]
    js = port("return input.map((t) => [port.normalize(t), port.ttlFor(t, false), port.tokens(t), port.callCost(t, true), port.callCost(t, false, true)]);", texts)
    for text, (clean, ttl, tokens, personal, shared) in zip(texts, js, strict=True):
        assert (clean, ttl, tokens) == (normalize(text), ttl_for(text, False), support.tokens(text))
        assert personal == pytest.approx(support.call_cost(text, True))
        assert shared == pytest.approx(support.call_cost(text, False, prefix_cache=True))


def test_the_similarities_match_scikit_learn():
    corpus = [q for q, _ in PAGE["questions"][:260]]
    asked = [*corpus[:120], "a", "How do I top up??", "zzz qqq", "I can't top-up — why?"]
    e = TfidfEmbedder(corpus, dims=None)
    want = e.encode(asked) @ e.encode(corpus).T
    js = port("const e = new port.Tfidf(input.corpus), v = input.corpus.map((t) => e.encode(t)); return input.asked.map((t) => { const a = e.encode(t); return v.map((b) => port.dot(a, b)); });",
              {"corpus": corpus, "asked": asked})
    assert np.abs(np.array(js) - want).max() < 1e-5


@pytest.mark.parametrize(("setting", "mode"), [(Setting(0.6, 10, 0.25), "full"), (Setting(0.5, 1, 0.0), "full"), (Setting(0.75, 10, 0.25), "question")])
def test_both_caches_serve_the_same_answers(setting, mode):
    # 900 arrivals for a few busy subjects, over enough hours for the short-lived answers to expire
    busy = {q for q, (_, which) in enumerate(PAGE["questions"]) if which % 5 == 0}
    stream = [a for a in ALL if a[1] in busy][:900]
    used = sorted({q for _, q, _ in stream})
    questions = [PAGE["questions"][q] for q in used]
    stream = [(6 * t, used.index(q), c) for t, q, c in stream]
    names = ["standard", "plus", "premium"]
    queries = [Query(t, questions[q][0], PAGE["intents"][questions[q][1]]["name"], f"c{c:04d}", names[PAGE["tiers"][c]]) for t, q, c in stream]
    e = TfidfEmbedder([t for t, _ in questions], dims=None)
    rows = replay(queries, e.encode([q.text for q in queries]), setting, mode=mode, shape=Shape(queries=len(queries)))
    js = port("""
      const e = new port.Tfidf(input.questions.map((q) => q[0])), near = port.pairs(input.questions.map((q) => e.encode(q[0])), 0), rows = [];
      const s = port.replayAll({ ...input, near }, input.setting, { each: (x) => rows.push([x.layer, x.servedFor, x.wrong, x.leak, x.stale, x.disagreed, x.similarity, x.cost, x.costPrefix]) });
      return { rows, s };""", {"questions": questions, "intents": PAGE["intents"], "tiers": PAGE["tiers"], "stream": stream,
                               "setting": {"threshold": setting.threshold, "neighbours": setting.neighbours, "band": setting.band, "mode": mode}})
    want = [[r["layer"], r["served_for"], r["wrong"], r["leak"], r["stale"], r["disagreed"]] for r in rows]
    assert [r[:6] for r in js["rows"]] == want
    assert np.abs(np.array([r[6] for r in js["rows"]]) - [r["similarity"] for r in rows]).max() < 1e-4
    assert [r[7:] for r in js["rows"]] == [pytest.approx([r["cost"], r["cost_prefix"]]) for r in rows]
    s = summary(rows)
    assert (js["s"]["semantic"], js["s"]["wrong"], js["s"]["leaks"], js["s"]["stale"], js["s"]["disagreed"]) == (
        s["semantic_hits"], s["wrong_semantic"], s["leaks"], s["stale"], s["disagreed"])
    assert js["s"]["semantic"] > 40 and js["s"]["exact"] > 100          # enough of each to mean something


def test_the_page_replays_the_benchmark():
    """The page's exact layer has to land on the benchmark's own numbers, since both answer the same 10,000 questions."""
    recorded = json.loads((DOCS / "data.json").read_text())["summary"]["variants"]["exact layer only"]
    s = port("input.near = input.questions.map(() => []); return port.replayAll(input, { semantic: false });", {**{k: PAGE[k] for k in ("questions", "intents", "tiers")}, "stream": ALL})
    assert s["n"] == recorded["queries"] and s["exact"] / s["n"] == recorded["exact_rate"]
    assert s["leaks"] == s["stale"] == 0
    assert round(s["costPrefix"] / 10, 2) == recorded["cost_per_1000"]["this cache + prefix cache"]
    assert {i["name"] for i in PAGE["intents"] if i["personal"]} <= data.PERSONAL
