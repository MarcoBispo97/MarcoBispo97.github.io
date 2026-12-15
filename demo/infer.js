/* Handwriting CNN inference in plain JavaScript (no libraries).
 * Model: 4 conv 3x3 (BN folded) + 2 dense, int8 weights per output channel.
 * Layout is NCHW, identical to PyTorch, so flatten order matches.
 */
(function (root) {
  function load(meta, buffer) {
    const layers = meta.layers.map(L => {
      const q = new Int8Array(buffer, L.wq, L.n);
      const s = new Float32Array(buffer, L.ws, L.out);
      const b = new Float32Array(buffer.slice(L.wb, L.wb + 4 * L.out));
      const per = L.n / L.out;
      const w = new Float32Array(L.n);
      for (let o = 0; o < L.out; o++) {
        const sc = s[o];
        for (let i = 0; i < per; i++) w[o * per + i] = q[o * per + i] * sc;
      }
      return { type: L.type, cin: L.in, cout: L.out, relu: L.relu, pool: !!L.pool, w, b };
    });
    return { classes: meta.classes, layers };
  }

  // 3x3 convolution, padding 1, stride 1, then ReLU.
  function conv(x, C, H, W, L) {
    const O = L.cout, HW = H * W, out = new Float32Array(O * HW), w = L.w;
    for (let o = 0; o < O; o++) {
      const op = o * HW;
      out.fill(L.b[o], op, op + HW);
      for (let c = 0; c < C; c++) {
        const ip = c * HW, wp = (o * C + c) * 9;
        for (let ky = 0; ky < 3; ky++) {
          const dy = ky - 1, y0 = dy < 0 ? 1 : 0, y1 = dy > 0 ? H - 1 : H;
          for (let kx = 0; kx < 3; kx++) {
            const wv = w[wp + ky * 3 + kx];
            if (wv === 0) continue;
            const dx = kx - 1, x0 = dx < 0 ? 1 : 0, x1 = dx > 0 ? W - 1 : W;
            for (let y = y0; y < y1; y++) {
              const orow = op + y * W, irow = ip + (y + dy) * W + dx;
              for (let xx = x0; xx < x1; xx++) out[orow + xx] += wv * x[irow + xx];
            }
          }
        }
      }
      if (L.relu) for (let i = op; i < op + HW; i++) if (out[i] < 0) out[i] = 0;
    }
    return out;
  }

  function pool2(x, C, H, W) {
    const h = H >> 1, w = W >> 1, out = new Float32Array(C * h * w);
    for (let c = 0; c < C; c++)
      for (let y = 0; y < h; y++)
        for (let xx = 0; xx < w; xx++) {
          const i = c * H * W + 2 * y * W + 2 * xx;
          out[c * h * w + y * w + xx] = Math.max(x[i], x[i + 1], x[i + W], x[i + W + 1]);
        }
    return out;
  }

  function dense(x, L) {
    const n = L.cin, out = new Float32Array(L.cout), w = L.w;
    for (let o = 0; o < L.cout; o++) {
      let s = L.b[o];
      const wp = o * n;
      for (let i = 0; i < n; i++) s += w[wp + i] * x[i];
      out[o] = L.relu && s < 0 ? 0 : s;
    }
    return out;
  }

  // input: Float32Array(784), 0..1, white ink on black, upright. Returns probabilities.
  function predict(model, input) {
    let x = input, C = 1, H = 28, W = 28;
    for (const L of model.layers) {
      if (L.type === 'conv') {
        x = conv(x, C, H, W, L);
        C = L.cout;
        if (L.pool) { x = pool2(x, C, H, W); H >>= 1; W >>= 1; }
      } else {
        x = dense(x, L);
      }
    }
    let m = -Infinity, sum = 0;
    for (const v of x) if (v > m) m = v;
    const p = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) sum += (p[i] = Math.exp(x[i] - m));
    for (let i = 0; i < p.length; i++) p[i] /= sum;
    return p;
  }

  root.HWModel = { load, predict };
})(typeof self !== 'undefined' ? self : globalThis);
