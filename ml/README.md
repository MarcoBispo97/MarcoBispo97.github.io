# Handwriting recognition for Portuguese — from data to production

A small CNN that reads one handwritten character, live, in the browser:
digits `0–9`, letters `A–Z` and `a–z`, and the Portuguese characters
`Ç ç Á á À à Â â Ã ã É é Ê ê Í í Ó ó Ô ô Õ õ Ú ú` (86 classes).

Everything is in one end-to-end notebook: [`handwriting_pt.ipynb`](handwriting_pt.ipynb).

| Step | What happens |
| --- | --- |
| Data | EMNIST ByClass (NIST), balanced to 2,000 train / 400 test images per class |
| Portuguese characters | Synthetic: real EMNIST letters plus programmatically drawn accents and cedillas, generated separately from the train and test splits |
| Normalisation | One rule shared by training and the browser: crop the ink, longest side 24 px, centre in 28×28 |
| Model | 4 conv 3×3 + BN, 2 dense, ~350k parameters, augmentation (rotation, scale, shear, stroke width; no horizontal flip) |
| Export | BatchNorm folded into the convolutions, int8 per-channel quantisation, binary `demo/model.bin` + manifest `demo/model.json` |
| Release tests | `demo/infer.js` (the file the site ships) runs in V8 and must match PyTorch; accuracy and size gates |
| Serving | Plain JavaScript in a Web Worker: no server, no per-request cost, drawings never leave the device |

**Upper vs lower case.** Pairs such as c/C, o/O, s/S and x/X have the same shape once a
character is normalised, so no image model can separate them. The demo resolves
them from context, like OCR systems do: the board has notebook lines, and the
stroke height (or, for p/y/j, dropping below the baseline) decides the case.

## Run it

```bash
python -m venv .venv
.venv/Scripts/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace handwriting_pt.ipynb
```

The notebook downloads EMNIST (~560 MB) into `data/` on first run. Set `QUICK=1` for a
one-epoch smoke test of the whole pipeline. Training takes about 30 minutes on a laptop CPU.
