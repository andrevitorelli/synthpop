"""Conditional Gaussian mixture model for p(y | c).

A full-covariance Gaussian mixture is fitted to the joint vector x = (c, y), with
c = (z, u′) the conditioning variables and y = (m_i, g−r, r−i, i−z) the photometry.
Conditioning on c is analytic. For component k, with the blocks of μ_k and Σ_k split into
c and y parts:

    w_k(c)        ∝ π_k 𝒩(c; μ_c,k, Σ_cc,k)
    μ_{y|c},k(c)  = μ_y,k + Σ_yc,k Σ_cc,k⁻¹ (c − μ_c,k)
    Σ_{y|c},k     = Σ_yy,k − Σ_yc,k Σ_cc,k⁻¹ Σ_cy,k

so p(y | c) = Σ_k w_k(c) 𝒩(y; μ_{y|c},k(c), Σ_{y|c},k). Weights are computed in log space
(logsumexp) and all solves use Cholesky factors; no explicit inverses are formed.

Symbols
-------
K : number of components (``n_components``).
D_c, D_y : dimensions of c and y (2 and 4 by default); D = D_c + D_y.
M : number of rows (galaxies) being conditioned on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from synthpop.photometry import PHOT_NAMES

COND_NAMES: tuple[str, ...] = ("z", "env")
"""Default names of the conditioning variables c = (z, u′)."""

FORMAT_VERSION = 1
"""Version of the ``.npz`` model file layout."""

_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class ConditionalMixture:
    """The mixture p(y | c) evaluated at M conditioning points.

    Attributes
    ----------
    log_weights : ndarray, shape (M, K)
        log w_k(c); each row satisfies logsumexp = 0.
    means : ndarray, shape (M, K, D_y)
        μ_{y|c},k(c).
    covariances : ndarray, shape (K, D_y, D_y)
        Σ_{y|c},k (independent of c).
    """

    log_weights: NDArray[np.float64]
    means: NDArray[np.float64]
    covariances: NDArray[np.float64]

    def moments(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Mean and covariance of the full mixture p(y | c) at each conditioning point.

        Returns
        -------
        mean : ndarray, shape (M, D_y)
        cov : ndarray, shape (M, D_y, D_y)
        """
        w = np.exp(self.log_weights)
        mean = np.einsum("mk,mky->my", w, self.means)
        second = np.einsum("mk,kyz->myz", w, self.covariances) + np.einsum(
            "mk,mky,mkz->myz", w, self.means, self.means
        )
        return mean, second - np.einsum("my,mz->myz", mean, mean)


class ConditionalGMM:
    """Gaussian mixture on x = (c, y), conditioned analytically on c.

    Parameters
    ----------
    n_components : int
        K, number of mixture components.
    reg_covar : float
        Regularisation added to covariance diagonals during fitting. The fit is done on
        standardised x (zero mean, unit variance per dimension), so this is in units of the
        per-dimension variance.
    max_iter, n_init, tol
        Passed to ``sklearn.mixture.GaussianMixture``.
    cond_names : tuple of str
        Names of the conditioning variables c (default ``("z", "env")``).
    phot_names : tuple of str
        Names of the modelled variables y (default ``PHOT_NAMES``).

    Attributes
    ----------
    weights_ : ndarray, shape (K,)
        Mixture weights π_k.
    means_ : ndarray, shape (K, D)
        Component means of x = (c, y), in original units.
    covariances_ : ndarray, shape (K, D, D)
        Component covariances of x, in original units.
    converged_ : bool or None
        Whether EM converged (``None`` for models built with :meth:`from_params`).
    """

    def __init__(
        self,
        n_components: int = 30,
        *,
        reg_covar: float = 1e-6,
        max_iter: int = 500,
        n_init: int = 1,
        tol: float = 1e-3,
        cond_names: tuple[str, ...] = COND_NAMES,
        phot_names: tuple[str, ...] = PHOT_NAMES,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if len(set(cond_names) | set(phot_names)) != len(cond_names) + len(phot_names):
            raise ValueError("cond_names and phot_names must be distinct")
        self.n_components = int(n_components)
        self.reg_covar = float(reg_covar)
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.tol = float(tol)
        self.cond_names = tuple(cond_names)
        self.phot_names = tuple(phot_names)
        self.converged_: bool | None = None
        self._fitted = False

    # ------------------------------------------------------------------ properties
    @property
    def n_cond(self) -> int:
        """D_c, dimension of c."""
        return len(self.cond_names)

    @property
    def n_phot(self) -> int:
        """D_y, dimension of y."""
        return len(self.phot_names)

    @property
    def n_parameters(self) -> int:
        """Number of free parameters of the joint mixture (for BIC)."""
        k, d = self.n_components, self.n_cond + self.n_phot
        return k * d + k * d * (d + 1) // 2 + k - 1

    @property
    def is_fitted(self) -> bool:
        """True once parameters are set (by :meth:`fit`, :meth:`from_params` or :meth:`load`)."""
        return self._fitted

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_params(
        cls,
        weights: ArrayLike,
        means: ArrayLike,
        covariances: ArrayLike,
        *,
        cond_names: tuple[str, ...] = COND_NAMES,
        phot_names: tuple[str, ...] = PHOT_NAMES,
    ) -> Self:
        """Build a model directly from joint mixture parameters.

        Parameters
        ----------
        weights : array_like, shape (K,)
            π_k; must be positive and sum to 1.
        means : array_like, shape (K, D)
            Means of x = (c, y), c first.
        covariances : array_like, shape (K, D, D)
            Symmetric positive-definite covariances of x.
        cond_names, phot_names : tuple of str
            Variable names; D = len(cond_names) + len(phot_names).
        """
        weights = np.atleast_1d(np.asarray(weights, dtype=np.float64))
        obj = cls(n_components=weights.size, cond_names=cond_names, phot_names=phot_names)
        obj._set_params(weights, means, covariances)
        return obj

    def fit(self, cond: ArrayLike, phot: ArrayLike, rng: np.random.Generator) -> Self:
        """Fit the joint mixture to (c, y) by EM.

        Parameters
        ----------
        cond : array_like, shape (N, D_c)
            Conditioning variables c = (z, u′) of the training galaxies.
        phot : array_like, shape (N, D_y)
            Photometry y = (m_i, g−r, r−i, i−z) of the training galaxies.
        rng : numpy.random.Generator
            Source of randomness for the EM initialisation.

        Returns
        -------
        ConditionalGMM
            ``self``.
        """
        c, y = self._check_cond(cond), self._check_phot(phot)
        if len(c) != len(y):
            raise ValueError("cond and phot must have the same number of rows")
        x = np.hstack([c, y])
        if len(x) < self.n_components:
            raise ValueError("fewer training rows than components")
        loc, scale = x.mean(axis=0), x.std(axis=0)
        if np.any(scale == 0.0):
            raise ValueError("a training column has zero variance")
        gm = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            reg_covar=self.reg_covar,
            max_iter=self.max_iter,
            n_init=self.n_init,
            tol=self.tol,
            random_state=int(rng.integers(0, 2**32 - 1)),
        )
        gm.fit((x - loc) / scale)
        self.converged_ = bool(gm.converged_)
        # Undo the standardisation exactly: x = loc + scale * x_std.
        means = gm.means_ * scale + loc
        covs = gm.covariances_ * np.outer(scale, scale)
        self._set_params(gm.weights_, means, covs)
        return self

    def _set_params(self, weights: ArrayLike, means: ArrayLike, covariances: ArrayLike) -> None:
        """Validate joint parameters and precompute the conditioning quantities."""
        k, dc, dy = self.n_components, self.n_cond, self.n_phot
        d = dc + dy
        w = np.asarray(weights, dtype=np.float64)
        mu = np.asarray(means, dtype=np.float64)
        cov = np.asarray(covariances, dtype=np.float64)
        if w.shape != (k,) or mu.shape != (k, d) or cov.shape != (k, d, d):
            raise ValueError(
                f"expected shapes ({k},), ({k}, {d}), ({k}, {d}, {d}); "
                f"got {w.shape}, {mu.shape}, {cov.shape}"
            )
        if np.any(w <= 0.0) or not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-8):
            raise ValueError("weights must be positive and sum to 1")
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
            raise ValueError("means and covariances must be finite")
        if not np.allclose(cov, np.swapaxes(cov, 1, 2), rtol=1e-10, atol=1e-12):
            raise ValueError("covariances must be symmetric")

        # Store π_k exactly as given so save/load is bit-exact; normalise only in log space.
        self.weights_ = w
        self._log_pi = np.log(w) - np.log(w.sum())
        self.means_ = mu
        self.covariances_ = cov
        try:
            self._chol_joint = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as err:
            raise ValueError("covariances must be positive definite") from err

        self._mu_c = mu[:, :dc]
        self._mu_y = mu[:, dc:]
        s_cc, s_cy, s_yy = cov[:, :dc, :dc], cov[:, :dc, dc:], cov[:, dc:, dc:]
        self._chol_cc = np.linalg.cholesky(s_cc)
        # Regression matrices, stored transposed: A_kᵀ = Σ_cc,k⁻¹ Σ_cy,k, shape (K, D_c, D_y).
        self._a_t = np.stack([cho_solve((self._chol_cc[j], True), s_cy[j]) for j in range(k)])
        # Σ_{y|c},k = Σ_yy,k − Σ_cy,kᵀ Σ_cc,k⁻¹ Σ_cy,k
        s_cond = s_yy - np.einsum("kcy,kcz->kyz", s_cy, self._a_t)
        self._cov_cond = 0.5 * (s_cond + np.swapaxes(s_cond, 1, 2))
        self._chol_cond = np.linalg.cholesky(self._cov_cond)
        # log π_k − ½ log|2π Σ_cc,k|, the c-independent part of log π_k 𝒩(c; μ_c,k, Σ_cc,k).
        logdet_cc = 2.0 * np.log(np.diagonal(self._chol_cc, axis1=1, axis2=2)).sum(axis=1)
        self._log_norm_c = self._log_pi - 0.5 * (dc * _LOG_2PI + logdet_cc)
        self._logdet_cond = 2.0 * np.log(np.diagonal(self._chol_cond, axis1=1, axis2=2)).sum(axis=1)
        self._fitted = True

    # ------------------------------------------------------------------ validation
    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("model has no parameters; call fit(), from_params() or load()")

    @staticmethod
    def _check_2d(a: ArrayLike, ncol: int, what: str) -> NDArray[np.float64]:
        arr = np.asarray(a, dtype=np.float64)
        if arr.ndim == 1 and ncol == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] != ncol:
            raise ValueError(f"{what} must have shape (N, {ncol}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{what} contains non-finite values")
        return arr

    def _check_cond(self, cond: ArrayLike) -> NDArray[np.float64]:
        return self._check_2d(cond, self.n_cond, "cond")

    def _check_phot(self, phot: ArrayLike) -> NDArray[np.float64]:
        return self._check_2d(phot, self.n_phot, "phot")

    # ------------------------------------------------------------- core algebra
    def _log_weights(self, c: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
        """log w_k(c), shape (M, K), and log p(c), shape (M,)."""
        log_joint = np.empty((len(c), self.n_components))
        for j in range(self.n_components):
            v = solve_triangular(self._chol_cc[j], (c - self._mu_c[j]).T, lower=True)
            log_joint[:, j] = self._log_norm_c[j] - 0.5 * np.einsum("im,im->m", v, v)
        log_marg = logsumexp(log_joint, axis=1)
        return log_joint - log_marg[:, None], log_marg

    def _cond_means(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """μ_{y|c},k(c) for all components, shape (M, K, D_y)."""
        diff = c[:, None, :] - self._mu_c[None, :, :]
        return self._mu_y[None, :, :] + np.einsum("mkc,kcy->mky", diff, self._a_t)

    # -------------------------------------------------------------------- public
    def condition(self, cond: ArrayLike) -> ConditionalMixture:
        """Evaluate the conditional mixture p(y | c) at each row of ``cond``.

        Parameters
        ----------
        cond : array_like, shape (M, D_c)
            Conditioning points c = (z, u′).

        Returns
        -------
        ConditionalMixture
            Log weights, conditional means and conditional covariances. Memory is
            O(M · K · D_y); for large M use :meth:`sample` / :meth:`logpdf`, which chunk.
        """
        self._require_fitted()
        c = self._check_cond(cond)
        log_w, _ = self._log_weights(c)
        return ConditionalMixture(log_w, self._cond_means(c), self._cov_cond.copy())

    def logpdf(
        self, phot: ArrayLike, cond: ArrayLike, *, chunk_size: int = 100_000
    ) -> NDArray[np.float64]:
        """Conditional log density log p(y | c).

        Parameters
        ----------
        phot : array_like, shape (M, D_y)
            Photometry y.
        cond : array_like, shape (M, D_c)
            Conditioning variables c.
        chunk_size : int
            Rows processed at a time (bounds memory).

        Returns
        -------
        ndarray, shape (M,)
        """
        self._require_fitted()
        y, c = self._check_phot(phot), self._check_cond(cond)
        if len(y) != len(c):
            raise ValueError("phot and cond must have the same number of rows")
        out = np.empty(len(y))
        for s in range(0, len(y), chunk_size):
            cs, ys = c[s : s + chunk_size], y[s : s + chunk_size]
            log_w, _ = self._log_weights(cs)
            resid = ys[:, None, :] - self._cond_means(cs)
            log_comp = np.empty_like(log_w)
            for j in range(self.n_components):
                v = solve_triangular(self._chol_cond[j], resid[:, j, :].T, lower=True)
                maha = np.einsum("im,im->m", v, v)
                log_comp[:, j] = -0.5 * (self.n_phot * _LOG_2PI + self._logdet_cond[j] + maha)
            out[s : s + chunk_size] = logsumexp(log_w + log_comp, axis=1)
        return out

    def log_joint(self, cond: ArrayLike, phot: ArrayLike) -> NDArray[np.float64]:
        """Joint log density log p(c, y) of the fitted mixture.

        Parameters
        ----------
        cond : array_like, shape (N, D_c)
        phot : array_like, shape (N, D_y)

        Returns
        -------
        ndarray, shape (N,)
        """
        self._require_fitted()
        c, y = self._check_cond(cond), self._check_phot(phot)
        if len(c) != len(y):
            raise ValueError("cond and phot must have the same number of rows")
        x = np.hstack([c, y])
        d = x.shape[1]
        logdet = 2.0 * np.log(np.diagonal(self._chol_joint, axis1=1, axis2=2)).sum(axis=1)
        log_comp = np.empty((len(x), self.n_components))
        for j in range(self.n_components):
            v = solve_triangular(self._chol_joint[j], (x - self.means_[j]).T, lower=True)
            log_comp[:, j] = self._log_pi[j] - 0.5 * (
                d * _LOG_2PI + logdet[j] + np.einsum("im,im->m", v, v)
            )
        return logsumexp(log_comp, axis=1)

    def score(self, cond: ArrayLike, phot: ArrayLike) -> float:
        """Mean joint log-likelihood per row, ⟨log p(c, y)⟩."""
        return float(np.mean(self.log_joint(cond, phot)))

    def bic(self, cond: ArrayLike, phot: ArrayLike) -> float:
        """Bayesian information criterion of the joint mixture on (c, y).

        BIC = −2 Σ log p(c, y) + n_parameters · ln N. Lower is better.
        """
        ll = self.log_joint(cond, phot)
        return float(-2.0 * ll.sum() + self.n_parameters * np.log(len(ll)))

    def _sample_once(
        self, c: NDArray[np.float64], rng: np.random.Generator, chunk_size: int
    ) -> NDArray[np.float64]:
        """One untruncated draw y ~ p(y | c) per row of c."""
        out = np.empty((len(c), self.n_phot))
        for s in range(0, len(c), chunk_size):
            cs = c[s : s + chunk_size]
            log_w, _ = self._log_weights(cs)
            # Gumbel-max trick: argmax_k(log w_k + G_k) ~ Categorical(w).
            k = np.argmax(log_w + rng.gumbel(size=log_w.shape), axis=1)
            mean = self._mu_y[k] + np.einsum("mc,mcy->my", cs - self._mu_c[k], self._a_t[k])
            eps = rng.standard_normal((len(cs), self.n_phot))
            out[s : s + chunk_size] = mean + np.einsum("myz,mz->my", self._chol_cond[k], eps)
        return out

    def sample(
        self,
        cond: ArrayLike,
        rng: np.random.Generator,
        *,
        mag_limit_i: float | None = None,
        mag_bright_i: float | None = None,
        max_rounds: int = 100,
        chunk_size: int = 100_000,
    ) -> NDArray[np.float64]:
        """Draw one y ~ p(y | c) for each row of ``cond``.

        The model describes detected galaxies, p(y | c, detected), so samples should be
        truncated with the same magnitude limits used for the training sample. Truncation is
        done by rejection: rows outside the limits are redrawn up to ``max_rounds`` times.

        Parameters
        ----------
        cond : array_like, shape (M, D_c)
            Conditioning points c = (z, u′).
        rng : numpy.random.Generator
            Source of randomness.
        mag_limit_i : float, optional
            Faint limit on m_i (keep m_i <= mag_limit_i). Requires ``"m_i"`` in phot_names.
        mag_bright_i : float, optional
            Bright limit on m_i (keep m_i >= mag_bright_i).
        max_rounds : int
            Maximum rejection rounds before giving up.
        chunk_size : int
            Rows processed at a time (bounds memory).

        Returns
        -------
        ndarray, shape (M, D_y)
            Samples of y.

        Raises
        ------
        RuntimeError
            If some rows still have no accepted sample after ``max_rounds``.
        """
        self._require_fitted()
        c = self._check_cond(cond)
        draw = self._sample_once(c, rng, chunk_size)
        if mag_limit_i is None and mag_bright_i is None:
            return draw
        if "m_i" not in self.phot_names:
            raise ValueError("magnitude limits need 'm_i' among phot_names")
        if mag_limit_i is not None and mag_bright_i is not None and mag_bright_i >= mag_limit_i:
            raise ValueError("need mag_bright_i < mag_limit_i")
        im = self.phot_names.index("m_i")
        hi = np.inf if mag_limit_i is None else mag_limit_i
        lo = -np.inf if mag_bright_i is None else mag_bright_i

        out = np.empty_like(draw)
        todo = np.arange(len(c))
        for _ in range(max_rounds):
            ok = (draw[:, im] >= lo) & (draw[:, im] <= hi)
            out[todo[ok]] = draw[ok]
            todo = todo[~ok]
            if todo.size == 0:
                return out
            draw = self._sample_once(c[todo], rng, chunk_size)
        raise RuntimeError(
            f"{todo.size} of {len(c)} rows had no sample within m_i ∈ [{lo}, {hi}] after "
            f"{max_rounds} rounds; these conditioning points are likely outside the model's "
            "support"
        )

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save parameters to ``.npz`` and metadata to a ``.meta.yaml`` sidecar.

        Parameters
        ----------
        path : str or Path
            Output file; must end in ``.npz``. The sidecar is written next to it as
            ``<stem>.meta.yaml``.
        metadata : dict, optional
            Extra provenance (config hash, git SHA, cuts, caveats, ...). Must be
            YAML-serialisable.

        Returns
        -------
        Path
            Path of the sidecar file.
        """
        self._require_fitted()
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("model path must end in .npz")
        np.savez(
            path,
            format_version=np.int64(FORMAT_VERSION),
            weights=self.weights_,
            means=self.means_,
            covariances=self.covariances_,
            cond_names=np.array(self.cond_names, dtype=str),
            phot_names=np.array(self.phot_names, dtype=str),
        )
        meta = {
            "model": "ConditionalGMM",
            "format_version": FORMAT_VERSION,
            "n_components": self.n_components,
            "cond_names": list(self.cond_names),
            "phot_names": list(self.phot_names),
            "reg_covar": self.reg_covar,
            "max_iter": self.max_iter,
            "n_init": self.n_init,
            "tol": self.tol,
            "converged": self.converged_,
            **(metadata or {}),
        }
        meta_path = path.with_name(path.stem + ".meta.yaml")
        with open(meta_path, "w") as fh:
            yaml.safe_dump(meta, fh, sort_keys=False)
        return meta_path

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a model written by :meth:`save` (no pickle).

        Parameters
        ----------
        path : str or Path
            The ``.npz`` file.
        """
        with np.load(path, allow_pickle=False) as f:
            version = int(f["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(f"unsupported model format version {version}")
            return cls.from_params(
                f["weights"],
                f["means"],
                f["covariances"],
                cond_names=tuple(str(s) for s in f["cond_names"]),
                phot_names=tuple(str(s) for s in f["phot_names"]),
            )


def select_n_components(
    cond_train: ArrayLike,
    phot_train: ArrayLike,
    cond_test: ArrayLike,
    phot_test: ArrayLike,
    k_grid: tuple[int, ...] | list[int],
    rng: np.random.Generator,
    **gmm_kwargs: Any,
) -> tuple[int, dict[int, float]]:
    """Choose K by the BIC of each candidate model evaluated on a held-out set.

    BIC_test(K) = −2 Σ_test log p(c, y) + n_parameters(K) · ln N_test.

    Parameters
    ----------
    cond_train, phot_train : array_like
        Training c = (z, u′) and y.
    cond_test, phot_test : array_like
        Held-out c and y (ideally a spatially separate region).
    k_grid : sequence of int
        Candidate K values.
    rng : numpy.random.Generator
        Randomness for the EM initialisations.
    **gmm_kwargs
        Passed to :class:`ConditionalGMM` (reg_covar, max_iter, n_init, tol, ...).

    Returns
    -------
    best_k : int
    bics : dict[int, float]
        Held-out BIC per K.
    """
    bics: dict[int, float] = {}
    for k in k_grid:
        model = ConditionalGMM(n_components=int(k), **gmm_kwargs).fit(cond_train, phot_train, rng)
        bics[int(k)] = model.bic(cond_test, phot_test)
    return min(bics, key=bics.__getitem__), bics
