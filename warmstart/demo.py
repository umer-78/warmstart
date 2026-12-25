"""Builds the live page's data: docs/data.json from results/bench.json and results/replay_rows.json, and
docs/replay.json, the same 10,000 questions the bench replays, for the port of the cache to answer again."""
import json

from . import data
from .bench import RESULTS, ROOT
from .replay import TIERS, traffic

WINDOW = 250


def build(out=ROOT / "docs"):
    r = json.loads((RESULTS / "bench.json").read_text())
    rows = json.loads((RESULTS / "replay_rows.json").read_text())
    series = []
    for start in range(0, len(rows), WINDOW):
        chunk = rows[start:start + WINDOW]
        series.append({"hour": round(chunk[-1]["t"] / 3600, 2), "at": start + len(chunk),
                       "hit": round(sum(x["layer"] != "miss" for x in chunk) / len(chunk), 4),
                       "exact": round(sum(x["layer"] == "exact" for x in chunk) / len(chunk), 4),
                       "semantic": round(sum(x["layer"] == "semantic" for x in chunk) / len(chunk), 4)})
    seen, pairs = set(), []
    for x in rows:
        if x["layer"] == "semantic" and not x["wrong"] and (x["text"], x["served_for"]) not in seen:
            seen.add((x["text"], x["served_for"]))
            pairs.append({"question": x["text"], "served_for": x["served_for"], "similarity": x["similarity"]})
    pairs.sort(key=lambda p: p["similarity"])
    step = max(1, len(pairs) // 12)
    curves = {name: e["curve"] for name, e in r["embedders"].items()}
    payload = {"summary": {k: r[k] for k in ("best", "prompt_change", "fee_change", "variants", "wrong_examples", "assumptions")},
               "embedders": {name: {k: e[k] for k in ("setting", "embed_ms", "held_out", "replay")} for name, e in r["embedders"].items()},
               "curves": curves, "series": series, "examples": pairs[::step][:12], "queries": len(rows)}
    out.mkdir(exist_ok=True)
    (out / "data.json").write_text(json.dumps(payload, indent=1))
    print(f"wrote docs/data.json: {len(series)} windows, {len(payload['examples'])} examples")
    return payload


def build_replay(out=ROOT / "docs"):
    """The replay's questions and arrivals, small enough to download: each arrival is the seconds since the
    one before (to a tenth), the question's number and the customer's."""
    stream = traffic("test", seed=2)
    questions = sorted({(q.text, q.intent) for q in stream})
    number = {q: i for i, q in enumerate(questions)}
    intents = sorted({i for _, i in questions})
    tiers = {q.customer: q.tier for q in stream}
    customers = max(int(c[1:]) for c in tiers) + 1
    names = [t for t, _ in TIERS]
    arrivals, last = [], 0
    for q in stream:
        now = round(10 * q.t)
        arrivals += [now - last, number[q.text, q.intent], int(q.customer[1:])]
        last = now
    payload = {"intents": [{"name": i, "personal": i in data.PERSONAL, "fees": i in data.FEES} for i in intents],
               "questions": [[t, intents.index(i)] for t, i in questions],
               "tiers": [names.index(tiers.get(f"c{c:04d}", names[0])) for c in range(customers)], "arrivals": arrivals}
    (out / "replay.json").write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return payload
