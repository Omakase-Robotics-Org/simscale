"""Resample real-arm recordings and fit simulation gains to joint motion."""

import numpy as np


def prepare_recording(record, sample_hz, physics_hz, trim_start=30, trim_end=30, max_seconds=0.):
    """Prepare one six-joint recording for batched simulation and scoring.

    Args:
        record: Mapping containing host timestamps ``t`` in seconds and
            ``(frames, 6)`` arrays of measured angles ``q`` and targets ``q_des``
            in radians. Supply measured velocities ``qd`` in radians per second
            when available. Otherwise velocities are estimated from the angles.
        sample_hz: Rate at which simulated and measured states are compared.
        physics_hz: Integration rate, an integer multiple of ``sample_hz``.
        trim_start: Scoring samples to exclude at the beginning of the sweep.
        trim_end: Scoring samples to exclude at the end.
        max_seconds: Duration from the first timestamp. Zero uses the full recording.

    Returns:
        A mapping with the scoring grid ``t``, interpolated ``q`` and ``qd``, initial
        states ``q0`` and ``qd0``, and one held position target in ``commands``
        per physics tick. ``decimation`` is the number of ticks between scoring
        samples. The ``score`` slice selects the samples used in the fit.
    """
    t = np.asarray(record['t'], dtype=float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Recording timestamps must be finite and strictly increasing')
    t = t - t[0]
    if (not np.isfinite([sample_hz, physics_hz, max_seconds]).all()
            or sample_hz <= 0 or physics_hz < sample_hz or trim_start < 0 or trim_end < 0):
        raise ValueError('Require physics_hz >= sample_hz > 0 and nonnegative trimming')
    decimation = round(physics_hz / sample_hz)
    if not np.isclose(decimation * sample_hz, physics_hz):
        raise ValueError('physics_hz must be an integer multiple of sample_hz')
    end = min(t[-1], max_seconds) if max_seconds > 0 else t[-1]
    times = np.arange(int(np.floor(end * sample_hz)) + 1) / sample_hz
    arrays = {}
    for key in ('q_des', 'q', 'qd'):
        if key in record:
            value = np.asarray(record[key], dtype=float)
        elif key == 'qd':
            value = np.gradient(arrays['q'], t, axis=0)
        else:
            raise ValueError(f'Missing recording field: {key}')
        if value.shape != (len(t), 6) or not np.isfinite(value).all():
            raise ValueError(f'{key} must be finite with shape (T,6)')
        arrays[key] = value
    if len(times) - trim_start - trim_end <= 20:
        raise ValueError('Too few samples after trimming')
    physics_times = np.arange((len(times) - 1) * decimation) / physics_hz
    # Apply each target on the first physics tick at or after host dispatch.
    # Feedback uses that host timestamp as an estimate of acquisition time.
    indices = np.searchsorted(t, physics_times + 1e-12, side='right') - 1
    commands = arrays['q_des'][np.maximum(indices, 0)]

    def resample(values):
        return np.column_stack([np.interp(times, t, joint) for joint in values.T])

    return dict(t=times, commands=commands, q=resample(arrays['q']), qd=resample(arrays['qd']),
                q0=arrays['q'][0], qd0=arrays['qd'][0], decimation=decimation,
                score=slice(trim_start, len(times) - trim_end))


def spectral_residual(q_sim, qd_sim, q_real, qd_real):
    """Return real and imaginary FFT errors for six joint angles and velocities.

    Each input has shape ``(scoring_samples, 6)``. Demeaning removes constant
    offsets. Each residual is scaled by its measured spectrum’s norm.
    """
    parts = []
    for j in range(6):
        for sim, real in ((q_sim[:, j], q_real[:, j]), (qd_sim[:, j], qd_real[:, j])):
            fs, fr = np.fft.rfft(sim - sim.mean()), np.fft.rfft(real - real.mean())
            delta = (fs - fr) / (np.linalg.norm(fr) + 1e-9)
            parts.extend((delta.real, delta.imag))
    return np.concatenate(parts)


def fit_lm(residual, x0, max_iters=25, lower=.1, upper=10., report=None):
    """Fit bounded gain ratios by batched finite-difference Levenberg–Marquardt.

    The ``residual`` callable maps a batch of parameter vectors to a batch of
    residual vectors. ``x0``, ``lower`` and ``upper`` use the same gain-ratio
    coordinates. The optional ``report`` callback receives each iteration record.

    Returns:
        The fitted ratios, half the squared residual norm, and the iteration history.
    """
    x = np.clip(np.asarray(x0, dtype=float), lower, upper)
    r = residual(x[None])[0]
    cost = .5 * r @ r
    lam, history = .01, []
    for it in range(max_iters):
        old_cost = cost
        # Difference inward at an upper bound instead of evaluating outside it.
        delta = .01 * np.maximum(np.abs(x), .1)
        delta = np.where(x + delta > upper, -delta, delta)
        batch = np.vstack([x, x + np.diag(delta)])
        values = residual(batch)
        jac = ((values[1:] - values[0]) / delta[:, None]).T
        normal, gradient = jac.T @ jac, jac.T @ values[0]
        improved = False
        for _ in range(6):
            step = np.linalg.solve(normal + lam * np.diag(np.diag(normal) + 1e-9), -gradient)
            candidate = np.clip(x + step, lower, upper)
            rr = residual(candidate[None])[0]
            candidate_cost = .5 * rr @ rr
            if candidate_cost < cost:
                x, r, cost = candidate, rr, float(candidate_cost)
                lam = max(lam * .4, 1e-6)
                improved = True
                break
            lam = min(lam * 3., 1e6)
        history.append(dict(iteration=it, cost=float(cost), improvement=float(old_cost-cost),
                            damping=lam, accepted=improved, ratios=x.tolist()))
        if report:
            report(history[-1])
        if not improved or old_cost - cost < 1e-7 * max(1., old_cost):
            break
    return x, float(cost), history
