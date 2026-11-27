"""Tests for the conditional GMM against analytic and Monte Carlo results."""

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, truncnorm

from synthpop.model import ConditionalGMM

DC, DY = 2, 4
D = DC + DY


def random_spd(rng, d, scale=1.0, jitter=0.3):
    a = rng.normal(size=(d, d)) * scale
    return a @ a.T / d + jitter * np.eye(d)


def random_model(rng, k, spread=1.5):
    weights = rng.dirichlet(np.full(k, 5.0))
    means = rng.normal(scale=spread, size=(k, D))
    covs = np.stack([random_spd(rng, D) for _ in range(k)])
    return ConditionalGMM.from_params(weights, means, covs)


def sample_joint(model, n, rng):
    """Independent joint sampler x ~ Σ π_k 𝒩(μ_k, Σ_k), used as ground truth."""
    k = rng.choice(model.n_components, size=n, p=model.weights_)
    x = np.empty((n, D))
    for j in range(model.n_components):
        sel = k == j
        x[sel] = rng.multivariate_normal(model.means_[j], model.covariances_[j], size=sel.sum())
    return x[:, :DC], x[:, DC:]


# ----------------------------------------------------------------------------- K = 1
def test_k1_matches_analytic_conditioning():
    rng = np.random.default_rng(10)
    mu = rng.normal(size=D)
    cov = random_spd(rng, D)
    model = ConditionalGMM.from_params([1.0], mu[None], cov[None])

    cond = rng.normal(size=(7, DC)) * 2.0
    mix = model.condition(cond)

    s_cc, s_cy, s_yy = cov[:DC, :DC], cov[:DC, DC:], cov[DC:, DC:]
    s_cc_inv = np.linalg.inv(s_cc)  # explicit inverse is fine as an independent reference
    expected_mean = mu[DC:] + (cond - mu[:DC]) @ s_cc_inv @ s_cy
    expected_cov = s_yy - s_cy.T @ s_cc_inv @ s_cy

    np.testing.assert_allclose(mix.log_weights, 0.0, atol=1e-12)
    np.testing.assert_allclose(mix.means[:, 0, :], expected_mean, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(mix.covariances[0], expected_cov, rtol=1e-10, atol=1e-12)

    y = rng.normal(size=(7, DY))
    expected_logpdf = [
        multivariate_normal(expected_mean[i], expected_cov).logpdf(y[i]) for i in range(7)
    ]
    np.testing.assert_allclose(model.logpdf(y, cond), expected_logpdf, rtol=1e-10)


# ----------------------------------------------------------------------------- K > 1
def test_logpdf_equals_joint_over_marginal():
    """log p(y | c) = log p(c, y) − log p(c), evaluated independently with scipy."""
    rng = np.random.default_rng(11)
    model = random_model(rng, k=4)
    cond, phot = sample_joint(model, 200, rng)
    x = np.hstack([cond, phot])

    log_joint = logsumexp(
        [
            np.log(model.weights_[j])
            + multivariate_normal(model.means_[j], model.covariances_[j]).logpdf(x)
            for j in range(4)
        ],
        axis=0,
    )
    log_marg = logsumexp(
        [
            np.log(model.weights_[j])
            + multivariate_normal(model.means_[j, :DC], model.covariances_[j, :DC, :DC]).logpdf(
                cond
            )
            for j in range(4)
        ],
        axis=0,
    )
    np.testing.assert_allclose(model.log_joint(cond, phot), log_joint, rtol=1e-10)
    np.testing.assert_allclose(model.logpdf(phot, cond), log_joint - log_marg, rtol=1e-9)


def test_monte_carlo_slab_matches_conditional_moments():
    """Sample the joint, keep a thin slab around c0, compare moments of y."""
    rng = np.random.default_rng(12)
    k = 3
    weights = np.array([0.4, 0.35, 0.25])
    means = rng.normal(scale=0.8, size=(k, D))
    covs = np.stack([random_spd(rng, D) for _ in range(k)])
    model = ConditionalGMM.from_params(weights, means, covs)

    c0 = means[:2, :DC].mean(axis=0)  # between two components, so the mixture matters
    mix = model.condition(c0[None])
    w0 = np.exp(mix.log_weights[0])
    assert np.sort(w0)[-2] > 0.1, "test setup: c0 should mix at least two components"
    mean_an, cov_an = (m[0] for m in mix.moments())

    cond, phot = sample_joint(model, 4_000_000, rng)
    h = 0.08
    sel = np.all(np.abs(cond - c0) < h, axis=1)
    y = phot[sel]
    n = len(y)
    assert n > 2000, f"test setup: only {n} points in the slab"

    # Means: 5σ tolerance from the empirical standard error.
    se_mean = y.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(y.mean(axis=0) - mean_an) < 5 * se_mean)

    # Covariances: 5σ tolerance from the empirical spread of the products.
    r = y - y.mean(axis=0)
    prod = r[:, :, None] * r[:, None, :]
    se_cov = prod.std(axis=0, ddof=1) / np.sqrt(n)
    assert np.all(np.abs(np.cov(y.T) - cov_an) < 5 * se_cov + 1e-3)

    # The model's own sampler at c0 must reproduce the analytic moments too.
    draws = model.sample(np.repeat(c0[None], 200_000, axis=0), rng)
    se_draw = draws.std(axis=0, ddof=1) / np.sqrt(len(draws))
    assert np.all(np.abs(draws.mean(axis=0) - mean_an) < 5 * se_draw)
    np.testing.assert_allclose(np.cov(draws.T), cov_an, atol=0.02)


def test_weights_normalised_and_finite_far_outside_training_range():
    rng = np.random.default_rng(13)
    model = random_model(rng, k=5)
    cond = np.array([[0.3, 0.0], [50.0, -50.0], [1e3, 1e3], [-1e4, 0.0], [0.0, 1e5]])
    mix = model.condition(cond)
    assert np.all(np.isfinite(mix.log_weights))
    np.testing.assert_allclose(np.exp(mix.log_weights).sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(logsumexp(mix.log_weights, axis=1), 0.0, atol=1e-12)
    assert np.all(np.isfinite(mix.means))
    y = rng.normal(size=(len(cond), DY))
    assert np.all(np.isfinite(model.logpdf(y, cond)))
    assert np.all(np.isfinite(model.sample(cond, rng)))


# ----------------------------------------------------------------------------- fitting
def test_fit_recovers_known_mixture():
    rng = np.random.default_rng(14)
    # Realistic scales: z ~ 0.1-1.2, u′ ~ N(0,1), m_i ~ 21-23, colours ~ 0-2.
    means = np.array(
        [
            [0.4, -0.5, 21.5, 1.2, 0.5, 0.3],
            [0.8, 0.7, 22.5, 0.6, 0.3, 0.2],
        ]
    )
    scales = np.array([0.1, 0.8, 0.6, 0.15, 0.1, 0.08])
    covs = []
    for _ in range(2):
        corr = random_spd(rng, D, jitter=1.0)
        dinv = 1.0 / np.sqrt(np.diag(corr))
        covs.append(np.outer(scales, scales) * corr * np.outer(dinv, dinv))
    truth = ConditionalGMM.from_params([0.6, 0.4], means, np.stack(covs))

    cond, phot = sample_joint(truth, 20_000, rng)
    model = ConditionalGMM(n_components=2, n_init=3).fit(cond, phot, rng)
    assert model.converged_

    test_cond, test_phot = sample_joint(truth, 5_000, rng)
    assert model.score(test_cond, test_phot) > truth.score(test_cond, test_phot) - 0.02

    c_eval = np.array([[0.4, -0.5], [0.6, 0.0], [0.8, 0.7]])
    m_fit, c_fit = model.condition(c_eval).moments()
    m_true, c_true = truth.condition(c_eval).moments()
    np.testing.assert_allclose(m_fit, m_true, atol=0.03)
    # Covariance errors in units of σ_i σ_j (i.e. correlation-coefficient scale).
    sig = np.sqrt(np.diagonal(c_true, axis1=1, axis2=2))
    assert np.all(np.abs(c_fit - c_true) / (sig[:, :, None] * sig[:, None, :]) < 0.05)


def test_bic_prefers_true_k():
    rng = np.random.default_rng(15)
    truth = random_model(rng, k=3, spread=3.0)
    cond, phot = sample_joint(truth, 6_000, rng)
    bics = {
        k: ConditionalGMM(n_components=k, n_init=2).fit(cond, phot, rng).bic(cond, phot)
        for k in (1, 3, 6)
    }
    assert min(bics, key=bics.get) == 3


# ----------------------------------------------------------------------------- sampling
def test_flux_limit_truncation():
    rng = np.random.default_rng(16)
    mu = np.array([0.5, 0.0, 22.0, 1.0, 0.5, 0.3])
    cov = np.diag([0.01, 1.0, 1.0, 0.04, 0.01, 0.01])
    model = ConditionalGMM.from_params([1.0], mu[None], cov[None])
    cond = np.tile([0.5, 0.0], (100_000, 1))

    draws = model.sample(cond, rng, mag_limit_i=22.5, mag_bright_i=20.0)
    assert np.all(draws[:, 0] <= 22.5) and np.all(draws[:, 0] >= 20.0)
    expected_mean = truncnorm(a=-2.0, b=0.5, loc=22.0, scale=1.0).mean()
    assert draws[:, 0].mean() == pytest.approx(expected_mean, abs=0.01)

    with pytest.raises(RuntimeError, match="outside the model's support"):
        model.sample(cond[:10], rng, mag_limit_i=5.0, max_rounds=3)
    with pytest.raises(ValueError):
        model.sample(cond[:10], rng, mag_limit_i=20.0, mag_bright_i=21.0)


def test_sampling_is_reproducible():
    model = random_model(np.random.default_rng(17), k=4)
    cond = np.random.default_rng(0).normal(size=(1000, DC))
    a = model.sample(cond, np.random.default_rng(42))
    b = model.sample(cond, np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, model.sample(cond, np.random.default_rng(43)))


# ----------------------------------------------------------------------------- I/O + checks
def test_save_load_round_trip(tmp_path):
    model = random_model(np.random.default_rng(18), k=3)
    path = tmp_path / "cgmm.npz"
    meta_path = model.save(path, metadata={"config_hash": "abc123", "mag_limit_i": 23.0})
    assert meta_path.name == "cgmm.meta.yaml" and meta_path.exists()
    assert "config_hash: abc123" in meta_path.read_text()

    loaded = ConditionalGMM.load(path)
    np.testing.assert_array_equal(loaded.weights_, model.weights_)
    np.testing.assert_array_equal(loaded.means_, model.means_)
    np.testing.assert_array_equal(loaded.covariances_, model.covariances_)
    assert loaded.cond_names == model.cond_names and loaded.phot_names == model.phot_names
    cond = np.zeros((50, DC))
    np.testing.assert_array_equal(
        loaded.sample(cond, np.random.default_rng(1)), model.sample(cond, np.random.default_rng(1))
    )
    with pytest.raises(ValueError):
        model.save(tmp_path / "cgmm.pkl")


def test_input_validation():
    rng = np.random.default_rng(19)
    with pytest.raises(RuntimeError):
        ConditionalGMM(3).condition(np.zeros((1, DC)))
    model = random_model(rng, k=2)
    with pytest.raises(ValueError):
        model.condition(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        model.logpdf(np.zeros((5, DY)), np.full((5, DC), np.nan))
    with pytest.raises(ValueError):
        ConditionalGMM.from_params([0.5, 0.6], np.zeros((2, D)), np.stack([np.eye(D)] * 2))
    with pytest.raises(ValueError):
        not_pd = np.eye(D)
        not_pd[0, 0] = -1.0
        ConditionalGMM.from_params([1.0], np.zeros((1, D)), not_pd[None])
