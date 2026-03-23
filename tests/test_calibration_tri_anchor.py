import numpy as np

from src.train.calibration import TriAnchorCalibrator, make_calibrator


def _manual_tri_anchor(pred, gold, q_min, eps):
    pred = np.asarray(pred, dtype=float)
    gold = np.asarray(gold, dtype=float)
    p_mean = pred.mean()
    g_mean = gold.mean()
    pc = pred - p_mean
    gc = gold - g_mean

    ss_x = float(np.dot(pc, pc))
    ss_xy = float(np.dot(pc, gc))

    sigma_x = float(pred.std())
    sigma_y = float(gold.std())

    alpha_ols = 1.0 if ss_x <= eps else ss_xy / ss_x
    alpha_var = sigma_y / (sigma_x + eps) if sigma_x > eps else 1.0

    if sigma_x <= eps or sigma_y <= eps:
        r = 0.0
    else:
        r = float(np.corrcoef(pred, gold)[0, 1])
        if not np.isfinite(r):
            r = 0.0

    q = min(max(r**2, min(max(q_min, eps), 1.0)), 1.0)
    w_r = (1.0 - q) / q
    w_v = (1.0 - q) * abs(float(np.log((sigma_x + eps) / (sigma_y + eps))))

    alpha = (alpha_ols + w_r * 1.0 + w_v * alpha_var) / (1.0 + w_r + w_v)
    beta = g_mean - alpha * p_mean
    return alpha, beta


def test_tri_anchor_matches_closed_form_without_clip():
    pred = np.array([1.2, 2.5, 3.0, 4.8, 5.3], dtype=float)
    gold = np.array([1.0, 2.1, 2.8, 4.0, 4.6], dtype=float)

    cal = TriAnchorCalibrator(enable_clip=False).fit(pred, gold)
    alpha, beta = _manual_tri_anchor(pred, gold, q_min=0.0025, eps=1e-8)

    assert np.isclose(cal.slope, alpha, atol=1e-10)
    assert np.isclose(cal.intercept, beta, atol=1e-10)


def test_tri_anchor_clip_bounds_applied():
    pred = np.array([1, 2, 3, 4, 5], dtype=float)
    gold = np.array([5, 4, 3, 2, 1], dtype=float)

    cal = TriAnchorCalibrator(enable_clip=True, clip_eps=0.05).fit(pred, gold)
    params = cal.get_params()

    rho = params['alpha_var']
    lower = rho * np.exp(-0.05)
    upper = rho * np.exp(0.05)

    assert lower <= cal.slope <= upper
    assert not np.isclose(cal.slope, params['alpha_before_clip'])


def test_tri_anchor_handles_constant_prediction():
    pred = np.array([2.0, 2.0, 2.0, 2.0], dtype=float)
    gold = np.array([1.0, 3.0, 5.0, 7.0], dtype=float)

    cal = TriAnchorCalibrator().fit(pred, gold)
    out = cal.transform(np.array([1.0, 2.0, 3.0], dtype=float))

    assert np.isfinite(cal.slope)
    assert np.isfinite(cal.intercept)
    assert np.all(np.isfinite(out))
    assert np.isclose(cal.q, 0.0025)


def test_make_calibrator_tri_anchor_factory():
    cal = make_calibrator(
        'tri_anchor',
        q_min=0.01,
        eps=1e-6,
        enable_clip=False,
        clip_eps=0.1,
    )

    assert isinstance(cal, TriAnchorCalibrator)
    assert cal.q_min == 0.01
    assert cal.eps == 1e-6
    assert cal.enable_clip is False
    assert cal.clip_eps == 0.1


def test_tri_anchor_outputs_required_params_keys():
    pred = np.array([1.0, 2.0, 4.0, 8.0], dtype=float)
    gold = np.array([1.1, 1.9, 4.2, 7.8], dtype=float)

    cal = TriAnchorCalibrator().fit(pred, gold)
    keys = set(cal.get_params().keys())

    required = {
        'method', 'intercept', 'slope',
        'alpha_ols', 'alpha_var', 'r', 'q', 'w_r', 'w_v',
        'enable_clip', 'clip_eps', 'alpha_before_clip',
    }
    assert required.issubset(keys)
