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
    postMessage({ type: 'ready', meta: { version: meta.version, params: meta.params, bytes: meta.bytes, metrics: meta.metrics } });
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message || e) });
  }
})();

onmessage = e => {
  if (!model) return;
  const t0 = performance.now();
  const p = HWModel.predict(model, e.data.pixels);
  postMessage({ type: 'pred', id: e.data.id, probs: p, ms: performance.now() - t0 }, [p.buffer]);
};
