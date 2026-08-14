# SpAE

Minimal code for the three experiments in the SpAE study. SpAE means
**Symplecticity-Preserving Autoencoder**.

## Files

```text
lattice.py       One-dimensional 6-12 crystal-lattice experiment and parameters
tokamak.py       Potential-Tokamak experiment and parameters
two_stream.py    Two-stream-instability experiment and parameters

learner/
  spae.py        Complete SpAE model, loss, training, checkpoint, and loading
  wsae.py        Complete WSAE model, loss, training, checkpoint, and loading
  hnn.py         Complete HNN, normalization, integrators, training, and rollout
  data.py        Data generation for all three systems
  reduction.py   POD, COT, cSVD, and NLP
  experiment.py  Shared no-leakage experiment workflow
  plot.py        Publication figures
  utils.py       Error metrics and result matrices
  common.py      Small shared reproducibility helpers
```

All paper parameters are written directly in the three root experiment files.
There is no hidden `src` implementation and no separate configuration folder.

## Run

Install the small dependency set:

```bash
python -m pip install -r requirements.txt
```

By default, each script trains SpAE and its HNN:

```bash
python lattice.py --device cuda
python tokamak.py --device cuda
python two_stream.py --device cuda
```

Run all manuscript methods with:

```bash
python lattice.py --workflow paper_all --device cuda
python tokamak.py --workflow paper_all --device cuda
python two_stream.py --workflow paper_all --device cuda
```

Use `--mode smoke --device cpu` for a very small end-to-end code check. Smoke
outputs are not scientific results.

The blind target trajectory is excluded from reducer fitting, normalization,
network training, and validation checkpoint selection.
