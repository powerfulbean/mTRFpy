"""Regression checks for trial-balanced cross-validation with unequal folds."""

import random
from pathlib import Path

import numpy as np
import pytest

from mtrf.model import TRF, load_sample_data
from mtrf.stats import crossval, neg_mse, nested_crossval, pearsonr


def _trials(n_trials):
    rng = np.random.default_rng(409)
    stimulus, response = [], []
    for i in range(n_trials):
        # Different lengths and signal-to-noise ratios: the trial, not
        # the number of samples in it, is the unit of the reported mean.
        s = rng.normal(size=(70 + 3 * i, 2))
        r = s @ np.array([[0.8, -0.4, 0.3], [0.2, 0.7, -0.9]])
        r += rng.normal(scale=0.1 + 0.3 * i, size=r.shape)
        stimulus.append(s)
        response.append(r)
    return stimulus, response


def _per_trial_reference(
    stimulus,
    response,
    fs,
    tmin,
    tmax,
    reg,
    k,
    seed,
    direction,
    metric,
    average=True,
    zeropad=True,
):
    """Fit each split separately and predict one held-out trial at a time."""
    indices = list(range(len(stimulus)))
    random.Random(seed).shuffle(indices)
    splits = np.array_split(indices, len(indices) if k == -1 else k)
    scores = []
    fold_means = []
    for i, test in enumerate(splits):
        train = np.concatenate(splits[:i] + splits[i + 1 :])
        model = TRF(direction=direction, metric=metric, zeropad=zeropad)
        model.train(
            [stimulus[j] for j in train],
            [response[j] for j in train],
            fs,
            tmin,
            tmax,
            reg,
        )
        fold_scores = [
            model.predict(stimulus[j], response[j], average=average)[1] for j in test
        ]
        scores.extend(fold_scores)
        fold_means.append(np.mean(fold_scores, axis=0))
    return np.mean(scores, axis=0), np.mean(fold_means, axis=0)


@pytest.mark.parametrize("n_trials,k", [(11, 4), (8, 4), (5, -1)])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("average", [True, False, [0]])
@pytest.mark.parametrize("metric", [pearsonr, neg_mse])
def test_cv_trial_mean(n_trials, k, direction, average, metric):
    stimulus, response = _trials(n_trials)
    fs, tmin, tmax, reg, seed = 20, -0.05, 0.1, 0.5, 12
    expected, old_mean = _per_trial_reference(
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        reg,
        k,
        seed,
        direction,
        metric,
        average,
    )
    observed = crossval(
        TRF(direction=direction, metric=metric),
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        reg,
        k=k,
        seed=seed,
        average=average,
        verbose=False,
    )
    if k == 4 and n_trials == 11:
        assert not np.allclose(expected, old_mean, rtol=1e-6, atol=1e-8)
    else:
        np.testing.assert_allclose(expected, old_mean, rtol=1e-12, atol=1e-12)
    assert np.shape(observed) == np.shape(expected)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("average", [True, [0]])
def test_regularization_selection_uses_trial_mean(direction, average):
    stimulus, response = _trials(11)
    fs, tmin, tmax, k, seed = 20, -0.05, 0.1, 4, 12
    regs = [0.01, 0.5, 5.0]
    expected = [
        _per_trial_reference(
            stimulus,
            response,
            fs,
            tmin,
            tmax,
            reg,
            k,
            seed,
            direction,
            neg_mse,
            average=average,
        )[0]
        for reg in regs
    ]
    model = TRF(direction=direction, metric=neg_mse)
    scores = model.train(
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        regs,
        k=k,
        seed=seed,
        average=average,
        verbose=False,
    )
    np.testing.assert_allclose(scores, expected, rtol=1e-10, atol=1e-12)
    assert model.regularization == regs[np.argmax(expected)]


def test_nested_cv_preserves_outer_fold_scores_and_selects_by_trial_mean():
    stimulus, response = _trials(11)
    fs, tmin, tmax, k, seed = 20, -0.05, 0.1, 4, 12
    regs = [0.01, 0.5, 5.0]
    splits = np.array_split(np.arange(len(stimulus)), k)
    expected_regs, expected_metrics = [], []
    for i, test in enumerate(splits):
        train = np.concatenate(splits[:i] + splits[i + 1 :])
        s_train, r_train = [stimulus[j] for j in train], [response[j] for j in train]
        scores = [
            _per_trial_reference(
                s_train,
                r_train,
                fs,
                tmin,
                tmax,
                reg,
                k - 1,
                seed,
                1,
                neg_mse,
            )[0]
            for reg in regs
        ]
        reg = regs[np.argmax(scores)]
        expected_regs.append(reg)
        model = TRF(metric=neg_mse)
        model.train(s_train, r_train, fs, tmin, tmax, reg)
        expected_metrics.append(
            np.mean([model.predict(stimulus[j], response[j])[1] for j in test])
        )
    metrics, best_regs = nested_crossval(
        TRF(metric=neg_mse),
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        regs,
        k=k,
        seed=seed,
        verbose=False,
    )
    np.testing.assert_allclose(metrics, expected_metrics, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(best_regs, expected_regs)


def test_cv_real_speech_eeg_trial_mean():
    stimulus, response, fs = load_sample_data(
        path=Path(__file__).parent / "data",
        n_segments=11,
    )
    # Use a few existing channels to keep this numerical regression fast.
    stimulus = [s[:, :2] for s in stimulus]
    response = [r[:, :4] for r in response]
    fs, tmin, tmax, reg, k, seed = int(fs), 0, 0.05, 10.0, 4, 12
    expected, fold_mean = _per_trial_reference(
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        reg,
        k,
        seed,
        1,
        pearsonr,
    )
    assert abs(expected - fold_mean) > 1e-6
    actual = crossval(
        TRF(),
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        reg,
        k=k,
        seed=seed,
        verbose=False,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("direction", [1, -1])
def test_channelwise_regularization_selection(direction):
    stimulus, response = _trials(11)
    fs, tmin, tmax, k, seed = 20, -0.05, 0.1, 4, 12
    regs = np.array([0.01, 0.5, 5.0])
    expected = np.stack(
        [
            _per_trial_reference(
                stimulus,
                response,
                fs,
                tmin,
                tmax,
                reg,
                k,
                seed,
                direction,
                neg_mse,
                average=False,
            )[0]
            for reg in regs
        ]
    )
    model = TRF(direction=direction, metric=neg_mse)
    scores = model.train(
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        regs,
        k=k,
        seed=seed,
        reg_per_y_channel=True,
        verbose=False,
    )
    np.testing.assert_allclose(scores, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(
        model.regularization, regs[np.argmax(expected, axis=0)]
    )


def test_unequal_fold_weighting_can_change_selected_regularization():
    stimulus, response = _trials(11)
    fs, tmin, tmax, k, seed = 20, -0.05, 0.1, 4, 13
    regs = [0.19, 0.30]
    reference = np.array(
        [
            _per_trial_reference(
                stimulus,
                response,
                fs,
                tmin,
                tmax,
                reg,
                k,
                seed,
                1,
                neg_mse,
            )
            for reg in regs
        ]
    )
    # The previous mean-of-fold-means and the per-trial mean favor
    # different candidates, not just slightly different reported scores.
    assert np.argmax(reference[:, 0]) == 1
    assert np.argmax(reference[:, 1]) == 0
    model = TRF(metric=neg_mse)
    observed = model.train(
        stimulus,
        response,
        fs,
        tmin,
        tmax,
        regs,
        k=k,
        seed=seed,
        verbose=False,
    )
    np.testing.assert_allclose(observed, reference[:, 0], rtol=1e-10, atol=1e-12)
    assert model.regularization == regs[1]
