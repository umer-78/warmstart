// The hero's scene: 77 towers, one for each topic people ask the bank about, the busiest in the middle.
// A tower is as tall as the answers it holds and as hot as it is useful: blue is never reused, ember is
// reused all the time. A blue spark comes down from the AI with a new answer; a warm one jumps off a tower
// when an answer is reused. A new prompt puts every fire out. Click a tower to ask about it.
export default function hearth(s) {
  const { THREE, live, night, lite, root, tick, label, plain, at, mesh, tilt, pick, colored, fill, rand, BAD } = s, phone = innerWidth < 760;
  tilt(phone ? 0.62 : 0.5);
  const topics = live.topics || [], K = topics.length, S = 1.02, spots = [], where = [];
  // a hexagonal spiral, so the busiest topics sit in the middle
  for (let q = 0, r = 0, ring = 0; spots.length < K; ring++) {
    if (!ring) { spots.push([0, 0]); continue; }
    [q, r] = [ring, 0];
    for (const [dq, dr] of [[-1, 1], [-1, 0], [0, -1], [1, -1], [1, 0], [0, 1]]) for (let i = 0; i < ring && spots.length < K; i++) { spots.push([q, r]); q += dq; r += dr; }
  }
  const xz = spots.map(([q, r]) => [S * Math.sqrt(3) * (q + r / 2) * 0.58, S * 1.5 * r * 0.58]);
  const COLD = new THREE.Color(night ? '#3f6a85' : '#8fb7cc'), ASH = new THREE.Color(night ? '#7a3a20' : '#d99a78'), EMBER = new THREE.Color(night ? '#e2571c' : '#d4541a'), HOT = new THREE.Color(night ? '#ffc05c' : '#f79a1f'), ink = new THREE.Color(night ? '#2a211b' : '#e9ddd0'), blue = new THREE.Color(night ? '#7fd0f5' : '#2f7fa8');
  const base = (at(mesh(new THREE.CylinderGeometry(5.1, 5.3, 0.22, 6), ink, { color: ink, roughness: 0.8, metalness: 0 }), 0, -0.13, 0));
  plain(base).userData.loose = true;
  root.add(base);
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.42, metalness: 0.05 });
  // the heat glows from inside: each tower's own colour, lit more the hotter it is
  mat.onBeforeCompile = (sh) => { sh.fragmentShader = sh.fragmentShader.replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\n float hot = smoothstep(0.02, 0.5, vColor.r - vColor.b);\n totalEmissiveRadiance += vColor.rgb * hot * ${night ? '1.15' : '0.35'};`); };
  const geo = new THREE.CylinderGeometry(0.47, 0.47, 1, 6);
  geo.translate(0, 0.5, 0);
  const towers = plain(new THREE.InstancedMesh(geo, mat, K));
  towers.frustumCulled = false; towers.castShadow = towers.receiveShadow = !lite;
  towers.setColorAt(0, COLD);
  root.add(towers);
  const room = plain(at(mesh(new THREE.BoxGeometry(8.4, 4.2, 6.4), ink), 0, 2.1, 0));
  room.material.visible = false;
  root.add(room);
  // the AI, high above
  const ai = new THREE.Group(), core = plain(mesh(new THREE.IcosahedronGeometry(0.42, 1), blue, { color: blue, emissive: blue, emissiveIntensity: night ? 0.9 : 0.35, flatShading: true, roughness: 0.4 })), ring = plain(mesh(new THREE.TorusGeometry(0.78, 0.025, 10, 80), blue, { color: blue, emissive: blue, emissiveIntensity: 0.6 }));
  ring.rotation.x = Math.PI / 2.3;
  ai.add(core, ring); ai.position.set(0, 4.9, 0); root.add(ai);
  label('the AI writes each new answer', ai, { dy: -30, cls: 'wide' });
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), P = new THREE.Vector3(), c = new THREE.Color();
  const cols = topics.map((t, i) => {
    where[t.i] = i;
    const hit = plain(at(mesh(new THREE.CylinderGeometry(0.5, 0.5, 1, 6), ink), xz[i][0], 0.5, xz[i][1])), top = new THREE.Object3D();
    hit.material.visible = false;
    top.position.set(xz[i][0], 0.3, xz[i][1]);
    root.add(hit, top);
    const col = { t, h: 0.06, heat: 0, flash: 0, hit, top, tag: null };
    pick(hit, () => live.topic?.(t.i), (on) => { col.over = on; });
    return col;
  });
  // the names of the few towers worth reading: the hottest, and the tallest cold one
  const tags = Array.from({ length: phone ? 2 : 4 }, () => { const o = new THREE.Object3D(); root.add(o); return { o, l: label('', o, { dy: -14, shy: true }), on: null }; });
  const N = lite ? 60 : 130, sparks = colored(N, lite ? 0.24 : 0.3, 1), pos = sparks.geometry.attributes.position.array, col = sparks.geometry.attributes.color.array, flying = [];
  sparks.userData.loose = true;
  pos.fill(999);
  root.add(sparks);
  const r = rand || Math.random;
  let relabel = 0;
  tick.push((t, dt) => {
    const k = 1 - Math.exp(-dt * 5), state = live.towers;
    for (const [i, layer, leak] of live.sparks?.splice(0) || []) if (flying.length < N) { flying.push({ i: where[i], layer, leak, u: 0, a: r() * 6.28, d: 0.3 + r() * 0.5 }); if (layer !== 'miss') cols[where[i]].flash = 1; }
    cols.forEach((w, i) => {
      const n = state?.[w.t.i], want = n ? 0.06 + Math.min(3.3, Math.sqrt(n.n) * 0.225) : 0.06;
      w.h += (want - w.h) * k; w.heat += ((n?.heat || 0) - w.heat) * k; w.flash *= Math.exp(-dt * 5);
      const heat = Math.min(1, w.heat * 1.15);
      if (heat < 0.18) c.copy(COLD).lerp(ASH, heat / 0.18); else if (heat < 0.5) c.copy(ASH).lerp(EMBER, (heat - 0.18) / 0.32); else c.copy(EMBER).lerp(HOT, heat * 2 - 1);
      c.multiplyScalar(1 + w.flash * 0.35 + (w.over ? 0.35 : 0));
      towers.setMatrixAt(i, M.compose(P.set(xz[i][0], 0, xz[i][1]), Q, V.set(1, w.h, 1)));
      towers.setColorAt(i, c);
      w.hit.scale.y = Math.max(0.2, w.h); w.hit.position.y = w.hit.scale.y / 2;
      w.top.position.y = w.h;
    });
    towers.instanceMatrix.needsUpdate = towers.instanceColor.needsUpdate = true;
    if ((relabel -= dt) < 0) {
      relabel = 1.4;
      const hot = cols.filter((w) => w.heat > 0.3 && w.h > 0.2).sort((a, b) => b.heat * Math.sqrt(b.t.asked) - a.heat * Math.sqrt(a.t.asked)).slice(0, phone ? 1 : 3), tall = cols.filter((w) => w.t.personal && w.heat < 0.3 && w.h > 0.6).sort((a, b) => b.h - a.h).slice(0, 1);
      tags.forEach((g, j) => { g.on = [...hot, ...tall][j] || null; g.l.text = g.on ? (g.on.t.personal ? `${g.on.t.label}: one per customer` : g.on.t.label) : ''; g.l.on = !!g.on; });
    }
    for (const g of tags) if (g.on) g.o.position.copy(g.on.top.position);
    ai.rotation.y = t * 0.5; core.scale.setScalar(1 + Math.sin(t * 4) * 0.03);
    pos.fill(999);
    for (let j = flying.length - 1; j >= 0; j--) {
      const f = flying[j], w = cols[f.i], miss = f.layer === 'miss';
      f.u += dt * (miss ? 1.25 : 1.6);
      if (f.u >= 1) { flying.splice(j, 1); continue; }
      const u = f.u, x = w.top.position.x, y = w.top.position.y, z = w.top.position.z;
      if (miss) { const e = u * u; pos[j * 3] = x * e; pos[j * 3 + 1] = 4.8 + (y - 4.8) * e; pos[j * 3 + 2] = z * e; blue.toArray(col, j * 3); } else {
        pos[j * 3] = x + Math.cos(f.a) * f.d * u; pos[j * 3 + 1] = y + 0.1 + 1.7 * u - 1.1 * u * u; pos[j * 3 + 2] = z + Math.sin(f.a) * f.d * u;
        (f.leak ? BAD : HOT).toArray(col, j * 3);
        for (let q = 0; q < 3; q++) col[j * 3 + q] *= 1 - u * 0.5;
      }
    }
    fill(sparks);
  });
}
