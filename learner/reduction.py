"""Linear symplectic reduction baselines with an explicit coordinate convention.

Public states use the project convention ``[p_1,...,p_N,q_1,...,q_N]``.
The classical formulas are evaluated internally in ``[q,p]`` ordering and are
converted back at the module boundary.  Keeping this conversion in one file
prevents the common silent p/q-ordering bug.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch

from .common import atomic_json_dump


def canonical_j_qp(degrees_of_freedom: int) -> np.ndarray:
    """Return the canonical matrix in [q, p] ordering."""
    eye = np.eye(degrees_of_freedom)
    zeros = np.zeros_like(eye)
    return np.block([[zeros, eye], [-eye, zeros]])


def pq_to_qp(array: np.ndarray) -> np.ndarray:
    """Convert row-major canonical states from [p, q] to [q, p]."""
    if array.shape[-1] % 2:
        raise ValueError("canonical state dimension must be even")
    half = array.shape[-1] // 2
    return np.concatenate((array[..., half:], array[..., :half]), axis=-1)


def qp_to_pq(array: np.ndarray) -> np.ndarray:
    """Convert row-major canonical states from [q, p] to [p, q]."""
    return pq_to_qp(array)


@dataclass
class LinearReducer:
    """A projection/reconstruction pair stored in [q, p] algebraic ordering."""

    method: str
    basis_qp: np.ndarray
    adjoint_qp: np.ndarray
    metadata: dict[str, Any]

    @property
    def full_dimension(self) -> int:
        return int(self.basis_qp.shape[0])

    @property
    def latent_dimension(self) -> int:
        return int(self.basis_qp.shape[1])

    def encode(self, states_pq: np.ndarray) -> np.ndarray:
        """Encode rows of full states into [p_r, q_r] latent coordinates."""
        states_qp = pq_to_qp(np.asarray(states_pq))
        latent_qp = states_qp @ self.adjoint_qp.T
        return qp_to_pq(latent_qp)

    def decode(self, states_pq: np.ndarray) -> np.ndarray:
        """Decode [p_r, q_r] latent rows into full [p, q] states."""
        latent_qp = pq_to_qp(np.asarray(states_pq))
        full_qp = latent_qp @ self.basis_qp.T
        return qp_to_pq(full_qp)

    def reconstruct(self, states_pq: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(states_pq))

    def save(self, output_dir: Union[str, Path]) -> None:
        """Save numeric matrices and portable metadata for an artifact bundle."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / f"{self.method}_basis_qp.npy", self.basis_qp)
        np.save(output_dir / f"{self.method}_adjoint_qp.npy", self.adjoint_qp)
        atomic_json_dump(self.metadata, output_dir / f"{self.method}_metadata.json")


def fit_linear_reducers(
    train_states_pq: np.ndarray,
    latent_dimension: int,
    nlp_config: dict[str, Any],
    device: Union[str, torch.device] = "cpu",
) -> dict[str, LinearReducer]:
    """Fit POD, cotangent lift, complex SVD, and constrained NLP reductions.

    Only `train_states_pq` is accepted by this function.  Callers therefore
    cannot accidentally pass the validation or blind target split into the
    reduction fit.
    """
    rows = np.asarray(train_states_pq, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] % 2:
        raise ValueError("train_states_pq must have shape [samples, 2N]")
    if latent_dimension <= 0 or latent_dimension % 2:
        raise ValueError("latent_dimension must be a positive even number")
    dof = rows.shape[1] // 2
    reduced_dof = latent_dimension // 2
    if reduced_dof > dof:
        raise ValueError("latent dimension exceeds full state dimension")

    nlp_settings = dict(nlp_config)
    batch_size = int(nlp_settings.pop("covariance_batch_size", 4096))
    pod_basis = _pod_basis_from_rows(rows, reduced_dof, device=device, batch_size=batch_size)
    cot_basis = _cotangent_basis_from_rows(rows, reduced_dof, device=device, batch_size=batch_size)
    csvd_basis = _complex_svd_basis_from_rows(
        rows, reduced_dof, device=device, batch_size=batch_size
    )
    nlp_max_samples = nlp_settings.pop("max_samples", 32768)
    rng = np.random.default_rng(int(nlp_settings.get("seed", 123)))
    selected = np.arange(len(rows))
    if nlp_max_samples is not None and len(rows) > int(nlp_max_samples):
        selected = np.sort(rng.choice(len(rows), size=int(nlp_max_samples), replace=False))
    sampled_rows = rows[selected]
    x_qp = pq_to_qp(sampled_rows).T
    nlp_basis, nlp_adjoint, nlp_info = _nonlinear_programming_basis(
        x_qp,
        reduced_dof,
        device=device,
        max_samples=None,
        **nlp_settings,
    )

    reducers: dict[str, LinearReducer] = {}
    for name, basis in {"POD": pod_basis, "COT": cot_basis, "cSVD": csvd_basis}.items():
        reducers[name] = LinearReducer(
            method=name,
            basis_qp=basis,
            adjoint_qp=basis.T,
            metadata={
                "method": name,
                "coordinate_order": "qp",
                "full_dimension": int(basis.shape[0]),
                "latent_dimension": int(basis.shape[1]),
                "fit_split": "train_only",
            },
        )
    reducers["NLP"] = LinearReducer(
        method="NLP",
        basis_qp=nlp_basis,
        adjoint_qp=nlp_adjoint,
        metadata={
            "method": "NLP",
            "coordinate_order": "qp",
            "full_dimension": int(nlp_basis.shape[0]),
            "latent_dimension": int(nlp_basis.shape[1]),
            "fit_split": "train_only",
            **nlp_info,
        },
    )
    return reducers


def _pod_basis_from_rows(
    rows_pq: np.ndarray, reduced_dof: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    """Compute the POD basis from a streamed covariance matrix.

    The left singular subspace of X equals the leading eigenspace of XX^T, so
    this avoids materializing a multi-gigabyte [state, sample] matrix.
    """
    basis_pq = _leading_real_vectors(rows_pq, 2 * reduced_dof, device=device, batch_size=batch_size)
    return pq_to_qp(basis_pq.T).T


def _cotangent_basis_from_rows(
    rows_pq: np.ndarray, reduced_dof: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    dof = rows_pq.shape[1] // 2
    covariance = _covariance_cotangent(rows_pq, dof, device=device, batch_size=batch_size)
    position_basis = _leading_eigenvectors(covariance, reduced_dof, device)
    zeros = np.zeros_like(position_basis)
    return np.block([[position_basis, zeros], [zeros, position_basis]])


def _complex_svd_basis_from_rows(
    rows_pq: np.ndarray, reduced_dof: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    dof = rows_pq.shape[1] // 2
    covariance = _covariance_complex(rows_pq, dof, device=device, batch_size=batch_size)
    basis = _leading_eigenvectors(covariance, reduced_dof, device)
    basis = basis[:, :reduced_dof]
    real, imaginary = np.real(basis), np.imag(basis)
    return np.block([[real, -imaginary], [imaginary, real]])


def _complex_svd_basis(q: np.ndarray, p: np.ndarray, reduced_dof: int) -> np.ndarray:
    """Small-matrix helper used only by the bounded NLP fit subset."""
    basis, _, _ = np.linalg.svd(q + 1j * p, full_matrices=False)
    basis = basis[:, :reduced_dof]
    real, imaginary = np.real(basis), np.imag(basis)
    return np.block([[real, -imaginary], [imaginary, real]])


def _cotangent_basis(q: np.ndarray, p: np.ndarray, reduced_dof: int) -> np.ndarray:
    """Small-matrix helper used only by the bounded NLP fit subset."""
    basis, _, _ = np.linalg.svd(np.hstack((q, p)), full_matrices=False)
    position_basis = basis[:, :reduced_dof]
    zeros = np.zeros_like(position_basis)
    return np.block([[position_basis, zeros], [zeros, position_basis]])


def _leading_real_vectors(
    rows: np.ndarray, rank: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    covariance = _covariance_real(rows, device=device, batch_size=batch_size)
    return _leading_eigenvectors(covariance, rank, device)


def _covariance_real(
    rows: np.ndarray, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    dimension = rows.shape[1]
    device = torch.device(device)
    if device.type == "cuda":
        covariance = torch.zeros((dimension, dimension), device=device, dtype=torch.float64)
        for start in range(0, len(rows), batch_size):
            batch = torch.as_tensor(
                np.ascontiguousarray(rows[start : start + batch_size]),
                device=device,
                dtype=torch.float64,
            )
            covariance.add_(batch.T @ batch)
        return covariance.cpu().numpy()
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    for start in range(0, len(rows), batch_size):
        batch = np.asarray(rows[start : start + batch_size], dtype=np.float64)
        covariance += batch.T @ batch
    return covariance


def _covariance_cotangent(
    rows_pq: np.ndarray, dof: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    device = torch.device(device)
    if device.type == "cuda":
        covariance = torch.zeros((dof, dof), device=device, dtype=torch.float64)
        for start in range(0, len(rows_pq), batch_size):
            batch = torch.as_tensor(
                np.ascontiguousarray(rows_pq[start : start + batch_size]),
                device=device,
                dtype=torch.float64,
            )
            p, q = batch[:, :dof], batch[:, dof:]
            covariance.add_(p.T @ p + q.T @ q)
        return covariance.cpu().numpy()
    covariance = np.zeros((dof, dof), dtype=np.float64)
    for start in range(0, len(rows_pq), batch_size):
        batch = np.asarray(rows_pq[start : start + batch_size], dtype=np.float64)
        p, q = batch[:, :dof], batch[:, dof:]
        covariance += p.T @ p + q.T @ q
    return covariance


def _covariance_complex(
    rows_pq: np.ndarray, dof: int, *, device: Union[str, torch.device], batch_size: int
) -> np.ndarray:
    device = torch.device(device)
    if device.type == "cuda":
        covariance = torch.zeros((dof, dof), device=device, dtype=torch.complex128)
        for start in range(0, len(rows_pq), batch_size):
            batch = torch.as_tensor(
                np.ascontiguousarray(rows_pq[start : start + batch_size]),
                device=device,
                dtype=torch.float64,
            )
            p, q = batch[:, :dof], batch[:, dof:]
            values = torch.complex(q, p)
            covariance.add_(values.T @ values.conj())
        return covariance.cpu().numpy()
    covariance = np.zeros((dof, dof), dtype=np.complex128)
    for start in range(0, len(rows_pq), batch_size):
        batch = np.asarray(rows_pq[start : start + batch_size], dtype=np.float64)
        values = batch[:, dof:] + 1j * batch[:, :dof]
        covariance += values.T @ values.conj()
    return covariance


def _leading_eigenvectors(
    covariance: np.ndarray, rank: int, device: Union[str, torch.device]
) -> np.ndarray:
    device = torch.device(device)
    if device.type == "cuda":
        _, vectors = torch.linalg.eigh(torch.as_tensor(covariance, device=device))
        return vectors[:, -rank:].flip(dims=(1,)).cpu().numpy()
    _, vectors = np.linalg.eigh(covariance)
    return vectors[:, -rank:][:, ::-1]


def _nonlinear_programming_basis(
    x_qp: np.ndarray,
    reduced_dof: int,
    *,
    iterations: int,
    learning_rate: float,
    symplectic_weight: float,
    device: Union[str, torch.device],
    basis_mode: str = "csvd",
    trial_dimension: Optional[int] = None,
    max_samples: Optional[int] = 32768,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit a symplectic basis within a larger COT or cSVD trial subspace.

    The formulation is the constrained NLP baseline used in the legacy code:
    reconstruction error plus a canonical-form penalty.  A fixed, seeded sample
    subset may be used for scalability; its size is saved in metadata.
    """
    dof = x_qp.shape[0] // 2
    trial_dimension = trial_dimension or min(dof, max(4 * reduced_dof, 16))
    if not reduced_dof <= trial_dimension <= dof:
        raise ValueError("trial_dimension must satisfy r <= trial_dimension <= N")
    q, p = x_qp[:dof], x_qp[dof:]
    if basis_mode == "csvd":
        trial_basis = _complex_svd_basis(q, p, trial_dimension)
    elif basis_mode == "cot":
        trial_basis = _cotangent_basis(q, p, trial_dimension)
    else:
        raise ValueError("basis_mode must be 'csvd' or 'cot'")

    sample_indices = np.arange(x_qp.shape[1])
    if max_samples is not None and x_qp.shape[1] > max_samples:
        rng = np.random.default_rng(seed)
        sample_indices = np.sort(rng.choice(x_qp.shape[1], size=max_samples, replace=False))
    x_fit = x_qp[:, sample_indices]

    device = torch.device(device)
    torch.manual_seed(seed)
    dtype = torch.float64
    x_tensor = torch.as_tensor(x_fit, dtype=dtype, device=device)
    trial_tensor = torch.as_tensor(trial_basis, dtype=dtype, device=device)
    j_full = torch.as_tensor(canonical_j_qp(dof), dtype=dtype, device=device)
    j_trial = torch.as_tensor(canonical_j_qp(trial_dimension), dtype=dtype, device=device)
    j_reduced = torch.as_tensor(canonical_j_qp(reduced_dof), dtype=dtype, device=device)

    coefficients = torch.zeros((2 * trial_dimension, 2 * reduced_dof), dtype=dtype, device=device)
    with torch.no_grad():
        coefficients[:reduced_dof, :reduced_dof] = torch.eye(
            reduced_dof, dtype=dtype, device=device
        )
        coefficients[trial_dimension : trial_dimension + reduced_dof, reduced_dof:] = torch.eye(
            reduced_dof, dtype=dtype, device=device
        )
        coefficients.add_(1e-4 * torch.randn_like(coefficients))
    coefficients.requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [coefficients],
        max_iter=25,
        lr=float(learning_rate),
        history_size=100,
        line_search_fn="strong_wolfe",
    )
    data_scale = torch.mean(x_tensor.square()).clamp_min(1e-30)
    last: dict[str, float] = {}

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        basis = trial_tensor @ coefficients
        adjoint = j_reduced.T @ basis.T @ j_full
        reconstruction = basis @ adjoint @ x_tensor
        reconstruction_loss = torch.mean((reconstruction - x_tensor).square()) / data_scale
        canonical_residual = coefficients.T @ j_trial @ coefficients - j_reduced
        symplectic_loss = (
            torch.linalg.matrix_norm(canonical_residual).square() / (2 * reduced_dof) ** 2
        )
        loss = reconstruction_loss + float(symplectic_weight) * symplectic_loss
        loss.backward()
        last.update(
            total=float(loss.detach().cpu()),
            reconstruction=float(reconstruction_loss.detach().cpu()),
            symplectic=float(symplectic_loss.detach().cpu()),
        )
        return loss

    for _ in range(int(iterations)):
        optimizer.step(closure)
    with torch.no_grad():
        basis = trial_tensor @ coefficients
        adjoint = j_reduced.T @ basis.T @ j_full
        symplectic_error = torch.linalg.matrix_norm(basis.T @ j_full @ basis - j_reduced)
    return (
        basis.detach().cpu().numpy(),
        adjoint.detach().cpu().numpy(),
        {
            "iterations": int(iterations),
            "learning_rate": float(learning_rate),
            "symplectic_weight": float(symplectic_weight),
            "basis_mode": basis_mode,
            "trial_dimension": int(trial_dimension),
            "fit_samples": int(x_fit.shape[1]),
            "final_total_loss": last.get("total"),
            "final_reconstruction_loss": last.get("reconstruction"),
            "final_symplectic_loss": last.get("symplectic"),
            "symplectic_matrix_frobenius_error": float(symplectic_error.detach().cpu()),
        },
    )
