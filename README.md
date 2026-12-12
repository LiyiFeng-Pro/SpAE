# SpAE: Learning symplectic model reduction

This repository accompanies the manuscript:

> **Learning symplectic model reduction based on an approximation theorem of
> symplectic embeddings**
> Liyi Feng, Yifa Tang, Yulin Xie, Ruili Zhang, and Aiqing Zhu.

SpAE means **symplecticity-preserving autoencoder**. The repository contains
the complete source for the three numerical benchmarks, the comparison
reducers, latent HNNs, and the scripts needed to verify released result
matrices and regenerate the numerical tables and figures.

## Choose the SpAE loss

All three entry points accept `--spae-loss` (also `--loss`). Try both objectives
on a small CPU problem after [installing the dependencies](#reference-software-environment).

```bash
python two_stream.py --mode smoke --device cpu --spae-loss reconstruction
python two_stream.py --mode smoke --device cpu --spae-loss truncation
```

| Option | Quantity minimized by SpAE | Logged metric |
|---|---|---|
| `reconstruction` (default) | Mean squared error between each input and its decoded reconstruction | `reconstruction_mse` |
| `truncation` | Frobenius norm of the discarded coordinates after the full symplectic transform, as in Section 3.3 | `truncation_fro` |

The command line overrides `CONFIG["spae"]["loss"]` in the experiment script.
Older configurations without this key keep the original reconstruction MSE.
The default output directory for truncation has a `_truncation` suffix.
If you set `--output` yourself, choose a separate directory for each run.

### From snapshots to a prediction

1. **Change coordinates.** Each row contains one snapshot in `[p, q]` order.
   [SpAE](learner/nn/spae.py) applies alternating gradient shears. Its
   `transform` method computes the encoding-side map $Y=T_\theta^{-1}(X)$.
2. **Reduce and reconstruct.** To reduce $2n$ variables to $2k$, `encode`
   keeps the first $k$ entries of each half of $Y$. The decoder inserts zeros
   for the discarded pairs and applies the inverse shears in reverse order.
   For example, reducing 8 to 4 keeps indices `[0, 1, 4, 5]` and discards
   `[2, 3, 6, 7]` (zero-based).
3. **Train SpAE.** For $B$ snapshots, let $P$ zero the discarded coordinates
   of each snapshot. [The two objectives](learner/spae.py) are

   $$
   L_{\mathrm{rec,MSE}}=\frac{\|D_\theta(E_\theta(X))-X\|_F^2}{2nB},
   \qquad
   L_{\mathrm{trunc}}=\|Y-P(Y)\|_F.
   $$

   The truncation loss needs only the discarded entries of $Y$. The norm is
   unsquared and unnormalized. Earlier experimental scripts used squared sums
   or means of the same residual, which changes gradient scaling. Training
   logs one minibatch per validation interval. Model selection uses the same
   objective on the entire validation split. The truncation norm depends on
   the number of snapshots, so training and validation values have different scales.

4. **Learn the dynamics.** After restoring the best reducer, the
   [HNN](learner/hnn.py) learns consecutive states within each encoded
   trajectory using one-step prediction MSE. The SpAE weights stay fixed.
   Prediction starts from the first blind state, advances the latent HNN,
   and decodes the predicted sequence.

The loss switch affects only SpAE training and its validation criterion.
The HNN receives the resulting latent trajectories. The comparison methods
and the original-space reconstruction and prediction metrics are unchanged.
Use [artifact verification](#exact-numerical-reproduction-from-released-artifacts)
to check the published values independently of training.

## Repository layout

```text
lattice.py       One-dimensional 6-12 crystal-lattice experiment
tokamak.py       Charged particles in Tokamak electromagnetic fields
two_stream.py    One-dimensional two-stream-instability experiment
reproduce.py     Verify released matrices and regenerate Tables 2-4/Figures 2-7
paper_results.csv  Numerical values reported in manuscript Tables 2-4

learner/
  experiment.py  Run the two stages, evaluate the blind trajectory, save results
  data/          One generator per system, shared trajectory storage in base.py
  nn/            Network definitions, independent of the training loops
    spae.py      Gradient shears, transform, encode, discarded_coordinates, decode
    hnn.py       Scalar Hamiltonian and vector field
    wsae.py      Weakly symplectic autoencoder
    henon_rom.py Hénon layers and reflectors for the lattice benchmark
    layers.py    Shared dense layers and canonical matrix
  spae.py        SpAE objectives, training and checkpoint loading
  hnn.py         Latent normalization, HNN training, checkpoint loading and rollout
  integrator.py  Gauss-Legendre and implicit midpoint steps for HNN
  reduction.py   POD, COT, cSVD, and NLP
  wsae.py        WSAE objective, training and checkpoint loading
  henon_rom.py   Hénon-ROM training and evaluation
  plot.py        Publication figures
  utils.py       Error metrics and standardized result matrices
  common.py      Seeding, device selection, data checks and file I/O
tests/test_spae.py  Projection, gradients, training, compatibility and CLI
```

The three root scripts hold the experiment parameters. To follow the training
sequence, start with [run_experiment](learner/experiment.py), then read
`_fit_reducers` and `_run_hnn` in the same file. Existing imports from
`learner.spae`, `learner.hnn`, `learner.wsae` and `learner.data` still work.

To inspect one batch without generating a dataset or starting training, run
the following from the repository root.

```python
import torch
import learner as ln

model = ln.nn.SymplecticityPreservingAutoencoder(
    full_dimension=8, latent_dimension=4, layers=2, width=16, activation="tanh"
)
x = torch.randn(32, 8)
z = model.encode(x)  # [32, 4]
x_hat = model.decode(z)  # [32, 8]
print(ln.spae_loss(model, x, "reconstruction").item())
print(ln.spae_loss(model, x, "truncation").item())
```

## Manuscript experiment contract

| Setting | Crystal lattice | Tokamak | Two-stream |
|---|---:|---:|---:|
| Full/latent dimension | 1000 / 8 | 3000 / 6 | 2000 / 10 |
| Train/validation/blind trajectories | 80 / 10 / 1 | 52 / 3 / 1 | 40 / 8 / 1 |
| Stored snapshots | 1000 (0-999) | 5000 (0-4999) | 1001 (0-1000) |
| Time step | 0.01 | 0.01 | 0.01 |
| Perturbation amplitude | 0.001 | 0.01 | 0.001 |
| SpAE reducer | 8x192, sigmoid | 6x256, tanh | 8x256, sigmoid |
| WSAE hidden widths | 512/256/128 | 512/256/128 | 768/384/192 |
| WSAE activation / alpha | ELU / 0.50 | ELU / 0.50 | ELU / 0.70 |
| SpAE latent HNN | 6x128, tanh | 6x128, tanh | 6x160, tanh |
| Latent integrator | implicit fourth-order SRK | implicit fourth-order SRK | implicit fourth-order SRK |

`paper_all` also evaluates Hénon-ROM for the crystal lattice. Its reducer uses
two width-300 Hénon layers followed by four G-reflectors, and its latent flow
uses two width-30 Hénon layers. All its scalar-potential networks use ELU.

## Reference software environment

The retained Tokamak experiment recorded the following environment:

- Python 3.12.3;
- NumPy 2.3.2;
- PyTorch 2.8.0+cu128;
- CUDA runtime 12.8 and cuDNN 9.10.2;
- Matplotlib 3.10.5.

The release requirements additionally pin pandas and pytest to versions used
for the public verification workflow. Create a clean environment; do not run
inside an unrelated Anaconda base environment containing binary packages built
against another NumPy major version.

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the recorded CUDA 12.8 environment, install the PyTorch wheel from its
official CUDA index before installing the remaining dependencies:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
python -m pip install -r requirements.txt
```

An NVIDIA GPU with at least 24 GB of memory is recommended for full retraining.
Artifact verification and figure regeneration run on CPU.

## Fast code check

The smoke mode uses tiny synthetic problems and is not a scientific result:

```bash
python -m pytest -q
python lattice.py --workflow paper_all --mode smoke --device cpu
python tokamak.py --workflow paper_all --mode smoke --device cpu
python two_stream.py --workflow paper_all --mode smoke --device cpu
```

## Fresh retraining

By default, each entry point trains SpAE with reconstruction MSE followed by
its latent HNN. Append `--spae-loss truncation` to any command below to use
the manuscript objective. The `paper_all` workflow selects the set of methods
and leaves the objective choice unchanged.

```bash
python lattice.py --device cuda
python tokamak.py --device cuda
python two_stream.py --device cuda
```

Run every manuscript comparison method with:

```bash
python lattice.py --workflow paper_all --device cuda
python tokamak.py --workflow paper_all --device cuda
python two_stream.py --workflow paper_all --device cuda
```

Each run writes the resolved configuration, data manifest, validation-selected
checkpoints, training histories, target reconstruction/prediction matrices,
global error table, figure data, and PNG/PDF figures under `outputs/`.

Fresh neural retraining is deterministic as far as supported by PyTorch, but
different GPU architectures or CUDA kernels may not reproduce identical
weights. Therefore, the immutable artifact bundle is the supported route for
exact reproduction of the published numerical values.

## Exact numerical reproduction from released artifacts

The public artifact bundle must have the following layout:

```text
paper_assets/
  lattice/
    metadata.json
    ground_truth.npy
    methods/<METHOD>/{reconstruction.npy,prediction.npy}
  tokamak/
    metadata.json
    ground_truth.npy
    methods/<METHOD>/{reconstruction.npy,prediction.npy}
  two_stream/
    metadata.json
    ground_truth.npy
    methods/<METHOD>/{reconstruction.npy,prediction.npy}
```

Every file is registered by byte size and SHA-256 in the corresponding
`metadata.json`. Verify all three systems and regenerate the paper outputs with:

```bash
python reproduce.py --assets /path/to/paper_assets --system all
```

Verification checks hashes, matrix shapes, method coverage, and all values in
`paper_results.csv`. The default numerical tolerance accounts only for the
rounding shown in Tables 2-4. Generated files are written to
`outputs/paper_reproduction/<SYSTEM>/`.

| Manuscript item | Reproduction output |
|---|---|
| Table 1 | parameters in `lattice.py`, `tokamak.py`, and `two_stream.py` |
| Table 2 | `lattice/results/error_summary.csv` |
| Figures 2-3 | `lattice/figures/` |
| Table 3 | `tokamak/results/error_summary.csv` |
| Figures 4-5 | `tokamak/figures/` |
| Table 4 | `two_stream/results/error_summary.csv` |
| Figures 6-7 | `two_stream/figures/` |

Figure 1 is a conceptual architecture diagram rather than a computational
result. Tables 2-4 and Figures 2-7 are fully determined by the released target,
reconstruction, and prediction matrices.

## No-leakage policy

- Reducers, normalizers, SpAE, WSAE, HNN, and Hénon-ROM parameters use training
  trajectories only.
- Checkpoints are selected using validation trajectories only.
- The blind target is excluded from training, normalization, hyperparameter
  tuning, and checkpoint selection.
- The target is read only after the selected checkpoint has been restored.

## Public archive

Before journal submission, the authors must:

1. upload the complete `paper_assets/` bundle to a permanent DOI repository;
2. place the DOI in this README and archive the matching source release;
3. submit a ZIP snapshot of that release as journal supplementary material.

The archive upload requires an author-owned account. The source code in this
repository is released under the BSD 3-Clause License; separately archived
data and model artifacts must state their own license in the archive record.

## Citation

Citation metadata are provided in `CITATION.cff`. Until the manuscript has a
final DOI, cite the title and authors shown at the top of this README together
with the immutable source release used for the computation.

## License

The source code is licensed under the BSD 3-Clause License. See `LICENSE`.
