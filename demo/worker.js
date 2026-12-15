/* Runs the model off the main thread so drawing never stutters. */
importScripts('infer.js');

let model = null;

(async () => {
  try {
    const meta = await (await fetch('model.json')).json();
    const buf = await (await fetch('model.bin')).arrayBuffer();
    model = HWModel.load(meta, buf);
    // warm-up so the first real prediction is fast
    HWModel.predict(model, new Float32Array(784));
    postMessage({ type: 'ready', meta: {
      version: meta.version, params: meta.params, bytes: meta.bytes, metrics: meta.metrics,
      classes: meta.classes, case_xheight: meta.case_xheight, case_descender: meta.case_descender,
      layers: meta.layers.map(L => ({ type: L.type, in: L.in, out: L.out, pool: L.pool })) } });
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
})();

// pixels: Float32Array(784); maxClass: 62 in English (no ç or accents), 86 in Portuguese
onmessage = e => {
  if (!model) return;
  const t0 = performance.now();
  const r = HWModel.trace(model, e.data.pixels, e.data.maxClass);
  const ms = performance.now() - t0;
  const transfer = [r.probs.buffer, ...r.acts.map(a => a.data.buffer)];
  postMessage({ type: 'pred', probs: r.probs, acts: r.acts, trees: r.trees, ms }, transfer);
};
