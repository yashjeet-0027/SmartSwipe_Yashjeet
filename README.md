# SmartSwipe ✦

AI-powered gallery cleanup. Point it at a folder of photos, swipe Keep or
Delete on a handful of them, and SmartSwipe learns your taste well enough to
auto-sort the rest — nothing gets permanently deleted, flagged photos just
get moved to a review folder for you to confirm.

## How it works

1. **Feature extraction** — every photo is passed once through a frozen
   MobileNetV2 backbone (ImageNet-pretrained, classifier head stripped) to get
   a 1280-dimensional embedding. This runs once per photo and is cached, so
   nothing is re-computed on later reruns.
2. **Active learning** — a lightweight logistic regression head is trained on
   your Keep/Delete labels as you go. Instead of asking you to label photos in
   a random or fixed order, it always surfaces the photo it's currently *least*
   sure about (uncertainty sampling) — so a small number of labels goes a long
   way.
3. **Auto-classification** — once you're done swiping (or hit early-finish),
   the trained model classifies every photo you didn't personally label.

Nothing is deleted outright. Anything flagged for deletion — by you or by the
model — is moved into a `_smartswipe_review/` subfolder inside your original
directory. You do the final delete yourself from there.

## Project structure

```
smartswipe/
├── app.py                  # entrypoint — page config, routing between screens
├── state.py                 # session state defaults and initialization
├── core/
│   ├── backbone.py          # MobileNetV2 loading + image transform
│   ├── embeddings.py        # folder scanning + feature extraction
│   ├── classifier.py        # the logistic regression model wrapper
│   └── active_learner.py    # uncertainty-sampling selection logic
├── ui/
│   ├── styles.py             # theme CSS
│   ├── components.py         # reusable UI helpers (stat boxes, labels)
│   └── screens/
│       ├── setup.py          # Screen 1 — load a folder
│       ├── swipe.py          # Screen 2 — label photos
│       └── done.py           # Screen 3 — review and process
└── utils/
    └── file_ops.py           # moves flagged photos to the review folder
```

The model (`core/classifier.py`) and the selection logic
(`core/active_learner.py`) are deliberately kept separate — swapping the
underlying classifier later doesn't require touching how batches are chosen.

## Requirements

- Python 3.9+
- `streamlit`
- `torch`, `torchvision`
- `scikit-learn`
- `Pillow`
- `numpy`

```bash
pip install streamlit torch torchvision scikit-learn pillow numpy
```

## Running it

```bash
cd smartswipe
streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`).

## Usage

1. **Setup** — enter the path to a folder of photos and hit *Load &
   Precompute*. Features are extracted once; every swipe after that is
   instant.
2. **Swipe** — label photos Keep or Delete. Once you've labeled at least one
   of each, the model activates and starts showing you its most uncertain
   photo each round, along with a live confidence readout. An early-finish
   option appears once you've labeled enough for the model to be useful.
3. **Done** — review a summary of what's being kept vs. flagged (including a
   preview of flagged photos), then hit *Process Gallery* to move flagged
   photos into `_smartswipe_review/` for a final manual check.

## Notes

- All processing is local — no photos leave your machine.
- The review folder is a safety net by design: SmartSwipe never deletes files
  directly, it only moves candidates somewhere you can double-check them.

## Roadmap

- Batch review (4 photos at a time, uniform cropped tiles, per-photo
  Keep/Delete with instant visual feedback) in place of one-at-a-time swiping
- Confidence-based stopping criteria with a live progress graph, alongside a
  guaranteed manual finish option after a fixed number of labels
