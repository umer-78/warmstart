// The heavy sums, off the page's thread: which questions are alike, and whole days replayed.
import { Tfidf, pairs, replayAll } from './warm-core.js';
let data;
onmessage = ({ data: { id, load, setting } }) => {
  if (load) {
    data = load;
    const e = new Tfidf(data.questions.map((q) => q[0]));
    data.near = pairs(data.questions.map((q) => e.encode(q[0])), 0.24);
    postMessage({ id, out: data.near });
  } else postMessage({ id, out: replayAll(data, setting) });
};
