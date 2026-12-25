"""Singlet spin sums at fixed charge and projected-tangent MARCH."""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from .optimizer import march_step


def choices_from_ranks(m, start, stop):
    """Vectorized combinadic unranking, with host int64 for rare large blocks."""
    n = 2 * m
    rank = np.arange(start, stop, dtype=np.int64)
    remaining = np.full(len(rank), m, np.int64)
    result = np.zeros((len(rank), n), bool)
    for k in range(n):
        table = np.asarray(
            [
                math.comb(n - k - 1, r) if 0 <= r <= n - k - 1 else 0
                for r in range(m + 1)
            ],
            np.int64,
        )
        count_zero = table[remaining]
        chosen = (remaining > 0) & (rank >= count_zero)
        result[:, k] = chosen
        rank -= np.where(chosen, count_zero, 0)
        remaining -= chosen
    if np.any(rank) or np.any(remaining):
        raise AssertionError("Combinadic unranking failed")
    return result


def fock_gauge(rows):
    rows = np.asarray(rows)
    n = rows.shape[-1] // 2
    up, down = rows[..., :n], rows[..., n:]
    later = np.cumsum(up[..., ::-1], axis=-1)[..., ::-1] - up
    return 1 - 2 * (np.sum(down * later, axis=-1, dtype=np.int64) % 2)


def targets(row, choices):
    row = np.asarray(row, np.int8)
    n = len(row) // 2
    charge = row[:n] + row[n:]
    single = np.flatnonzero(charge == 1)
    up = np.broadcast_to((charge == 2).astype(np.int8), (len(choices), n)).copy()
    down = up.copy()
    up[:, single] = choices
    down[:, single] = 1 - choices
    return np.concatenate((up, down), axis=1)


def coefficients(row, choices):
    row = np.asarray(row)
    n = len(row) // 2
    single = np.flatnonzero(row[:n] + row[n:] == 1)
    m = len(single) // 2
    distance = np.sum(choices & ~row[single].astype(bool)[None, :], axis=1)
    table = np.asarray(
        [(-1.0) ** l / ((m + 1) * math.comb(m, l)) for l in range(m + 1)]
    )
    return table[distance] * fock_gauge(row) * fock_gauge(targets(row, choices))


def exact_ratio(row, evaluate, batch=1024):
    row = np.asarray(row)
    n = len(row) // 2
    m = int(np.count_nonzero(row[:n] + row[n:] == 1)) // 2
    source = evaluate(row[None, :])
    log = float(np.asarray(source["logdet"])[0])
    sign = complex(np.asarray(source["sign"])[0])
    if not np.isfinite(log) or not abs(sign):
        raise FloatingPointError("Source at a wavefunction node")
    count = math.comb(2 * m, m)
    total = 0j
    compensation = 0j
    for start in range(0, count, batch):
        choices = choices_from_ranks(m, start, min(start + batch, count))
        rows = targets(row, choices)
        value = evaluate(rows)
        ratio = (
            np.asarray(value["sign"], np.complex128)
            * np.conj(sign)
            * np.exp(np.asarray(value["logdet"], np.float64) - log)
        )
        increment = np.dot(coefficients(row, choices), ratio)
        if not np.isfinite(increment):
            raise FloatingPointError("Invalid projected amplitude")
        y = increment - compensation
        new = total + y
        compensation = (new - total) - y
        total = new
    return total, count


def random_targets(rows, count, rng):
    rows = np.asarray(rows, np.int8)
    n = rows.shape[1] // 2
    single = rows[:, :n] + rows[:, n:] == 1
    counts = single.sum(axis=1)
    if np.any(counts != counts[0]):
        raise ValueError("Group must have fixed m")
    m = int(counts[0]) // 2
    if m < 2:
        raise ValueError("Small sectors require exact summation")
    up = np.stack(
        [np.flatnonzero(s & r[:n].astype(bool)) for s, r in zip(single, rows)]
    )
    down = np.stack(
        [np.flatnonzero(s & r[n:].astype(bool)) for s, r in zip(single, rows)]
    )
    owners = np.repeat(np.arange(len(rows)), count)
    l = rng.binomial(m, 0.5, len(owners))
    invalid = (l == 0) | (l == m)
    while np.any(invalid):
        l[invalid] = rng.binomial(m, 0.5, int(invalid.sum()))
        invalid = (l == 0) | (l == m)
    off = np.take_along_axis(
        up[owners], np.argsort(rng.random((len(owners), m)), axis=1), axis=1
    )
    on = np.take_along_axis(
        down[owners], np.argsort(rng.random((len(owners), m)), axis=1), axis=1
    )
    selected = np.arange(m)[None, :] < l[:, None]
    indices = np.broadcast_to(np.arange(len(owners))[:, None], off.shape)[selected]
    result = rows[owners].copy()
    result[indices, off[selected]] = 0
    result[indices, n + off[selected]] = 1
    result[indices, on[selected]] = 1
    result[indices, n + on[selected]] = 0
    weight = (
        (1 - 2 * (l % 2))
        * ((2.0**m - 2) / (m + 1))
        * fock_gauge(rows)[owners]
        * fock_gauge(result)
    )
    return result, weight.reshape(len(rows), count)


def batch_ratios(rows, source, evaluate, rng, count=1024, replicas=4, batch=1024):
    rows = np.asarray(rows, np.int8)
    n = rows.shape[1] // 2
    m = ((rows[:, :n] + rows[:, n:]) == 1).sum(axis=1) // 2
    answer = np.zeros((len(rows), replicas), np.complex128)
    waves = 0
    source_log = np.asarray(source["logdet"], np.float64)
    source_phase = np.asarray(source["sign"], np.complex128)

    def forward_ratio(candidates, owners):
        nonlocal waves
        result = []
        for offset in range(0, len(candidates), batch):
            subset = candidates[offset : offset + batch]
            owner = owners[offset : offset + batch]
            w = evaluate(subset)
            values = (
                np.asarray(w["sign"], np.complex128)
                * np.conj(source_phase[owner])
                * np.exp(np.asarray(w["logdet"], np.float64) - source_log[owner])
            )
            if not np.isfinite(values).all():
                raise FloatingPointError("Invalid neural spin ratios")
            result.append(values)
        waves += len(candidates)
        return np.concatenate(result)

    for value in np.unique(m):
        indices = np.flatnonzero(m == value)
        if value <= 4:
            choices = choices_from_ranks(
                int(value), 0, math.comb(2 * int(value), int(value))
            )
            for index in indices:
                candidates = targets(rows[index], choices)
                ratio = forward_ratio(candidates, np.full(len(candidates), index))
                answer[index, :] = coefficients(rows[index], choices) @ ratio
            continue
        subset = rows[indices]
        single = subset[:, :n] + subset[:, n:] == 1
        complement = subset.copy()
        complement[:, :n] = np.where(single, subset[:, n:], subset[:, :n])
        complement[:, n:] = np.where(single, subset[:, :n], subset[:, n:])
        flipped = forward_ratio(complement, indices)
        endpoint = (
            1
            + ((-1.0) ** int(value))
            * fock_gauge(subset)
            * fock_gauge(complement)
            * flipped
        ) / (value + 1)
        answer[indices, :] = endpoint[:, None]
        for rep in range(replicas):
            candidates, weights = random_targets(subset, count, rng)
            owner = np.repeat(indices, count)
            ratio = forward_ratio(candidates, owner).reshape(len(indices), count)
            answer[indices, rep] += np.mean(weights * ratio, axis=1)
    return answer, waves


def draw_terms(rows, energies, baseline, rng, budget=512):
    rows = np.asarray(rows, np.int8)
    energies = np.asarray(energies)
    n = rows.shape[1] // 2
    m = ((rows[:, :n] + rows[:, n:]) == 1).sum(-1) // 2
    score = (2.0**m / (m + 1)) * np.maximum(
        abs(energies - baseline), 0.005 * n / 2.642184
    )
    requested = budget * score / max(score.mean(), 1e-15)
    counts = np.clip(
        2.0 ** np.ceil(np.log2(np.maximum(requested, 128))), 128, 32768
    ).astype(int)
    result = []
    owners = []
    weights = []
    for value in np.unique(m):
        indices = np.flatnonzero(m == value)
        if value <= 4:
            choices = choices_from_ranks(
                int(value), 0, math.comb(2 * int(value), int(value))
            )
            for index in indices:
                candidate = targets(rows[index], choices)
                result.append(candidate)
                owners.append(np.full(len(candidate), index))
                weights.append(coefficients(rows[index], choices))
            continue
        subset = rows[indices]
        single = subset[:, :n] + subset[:, n:] == 1
        flipped = np.concatenate(
            [
                np.where(single, subset[:, n:], subset[:, :n]),
                np.where(single, subset[:, :n], subset[:, n:]),
            ],
            axis=1,
        )
        result.extend([subset, flipped])
        owners.extend([indices, indices])
        weights.extend(
            [
                np.full(len(indices), 1 / (value + 1)),
                ((-1.0) ** int(value))
                * fock_gauge(subset)
                * fock_gauge(flipped)
                / (value + 1),
            ]
        )
        for count in np.unique(counts[indices]):
            chosen = indices[counts[indices] == count]
            candidate, weight = random_targets(rows[chosen], int(count), rng)
            result.append(candidate)
            owners.append(np.repeat(chosen, count))
            weights.append(weight.ravel() / count)
    return (
        np.concatenate(result),
        np.concatenate(owners),
        np.concatenate(weights),
        counts,
    )


SETTINGS = dict(
    mu=0.95, beta2=0.995, eps=0.001, damping=0.045, norm=2.1e-5, warmup=20.0, lr0=8000.0
)
CAP = 0.001


def pack(owner, weights, n, block=130, batch=2):
    # draw_terms emits two exact endpoints and multiples of 128 stochastic draws.
    order = np.argsort(owner, kind="stable")
    counts = np.bincount(owner, minlength=n)
    blocks = (counts + block - 1) // block
    size = ((blocks.sum() + batch - 1) // batch) * batch
    ids = np.zeros(size, np.int32)
    ids[: blocks.sum()] = np.repeat(np.arange(n), blocks)
    pos = np.arange(len(order)) + np.repeat(
        np.cumsum(blocks * block - counts) - (blocks * block - counts), counts
    )
    ix = np.zeros(size * block, np.int32)
    co = np.zeros(size * block, np.float32)
    ix[pos], co[pos] = order, weights[order]
    return (
        ids.reshape(-1, batch),
        ix.reshape(-1, batch, block),
        co.reshape(-1, batch, block),
    )


def make_scores(net, p, budget=192):
    theta, unpack = ravel_pytree(p)

    def block(flat, x, weights, log, phase):
        p = unpack(flat)

        def amplitude(row):
            amp, anchor = net.score_apply(p, row, raw=True)
            return amp * jnp.exp(anchor - log) * jnp.conj(phase)

        value = jnp.sum(weights * jax.vmap(amplitude)(x))
        return jnp.stack((value.real, value.imag)), value

    grad = jax.vmap(jax.jacrev(block, has_aux=True), in_axes=(None, 0, 0, 0, 0))

    @partial(jax.jit, donate_argnums=(0, 1))
    def add(q, r, flat, rows, logs, phases, ids, ix, co):
        # Use each owner's own row for zero-weight padding to avoid overflow.
        x = rows[ix]
        dq, dr = grad(flat, x, co, logs[ids], phases[ids])
        return q.at[ids].add(dq), r.at[ids].add(dr)

    def calculate(p, x, owner, weights, w):
        n = len(w["logdet"])
        ids, ix, co = pack(owner, weights, n)
        # Only the two endpoints carry exact weights for large spin sectors.
        ix = np.where(co != 0, ix, ix[:, :, :1])
        flat = ravel_pytree(p)[0]
        # The adaptive draw count varies each step. Keep the compiled gather shape fixed.
        # Bound rounding, per-row floor, and the two exact endpoints.
        buf = np.empty((n * (2 * budget + 130), x.shape[1]), dtype=x.dtype)
        assert len(x) <= len(buf)
        buf[: len(x)] = x
        buf[len(x) :] = 0
        rows = jnp.asarray(buf)
        q = jnp.zeros((n, 2, theta.size), jnp.float32)
        r = jnp.zeros(n, jnp.complex64)
        for k in range(len(ids)):
            q, r = add(q, r, flat, rows, w["logdet"], w["sign"], ids[k], ix[k], co[k])
        return q, r

    return calculate


@jax.jit
def update(q, r, residual, m, v, count):
    # Project the normalization and phase modes out of P0 dpsi / psi_ref.
    # Rotate first so that r becomes real. Do not divide by noisy mean(Re r).
    mag = abs(r)
    phase = jnp.where(mag > 0, r / jnp.where(mag > 0, mag, 1.0), 1.0 + 0j)
    length = jnp.linalg.norm(mag)
    root = mag / length
    c, s = phase.real[:, None], phase.imag[:, None]

    def center(x):
        return (x - root[:, None] * (root @ x)[None, :]) / length

    a = jnp.concatenate(
        (center(c * q[:, 0] + s * q[:, 1]), center(c * q[:, 1] - s * q[:, 0]))
    )
    y = residual * jnp.conj(phase) / length
    b = jnp.concatenate((y.real, y.imag))
    delta, m, v, info = march_step(a, b, m, v, count, sample_root=root, **SETTINGS)
    scale = jnp.minimum(1.0, CAP / jnp.maximum(info["sr_metric_step"], 1e-20))
    stats = dict(
        metric_step=scale * info["sr_metric_step"],
        param_step=scale * info["update_norm"],
        residual=info["sr_primal_residual"],
        force_dot_direction=info["sr_force_dot_direction"],
        norm2=jnp.mean(mag**2),
        ess=1.0 / jnp.sum(root**4),
        den=r.real.mean(),
        scale=scale,
    )
    return delta * scale, m, v, stats


def validate_update():
    rng = np.random.default_rng(515)
    n, d = 20, 11

    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    q, r, e = z((n, d)), z(n), z(n)
    r[0] = 0
    m, v = rng.normal(size=d), rng.uniform(0.1, 3.0, d)
    delta, direction, var, _ = update(
        jnp.asarray(np.stack([q.real, q.imag], 1), jnp.float32),
        jnp.asarray(r, jnp.complex64),
        jnp.asarray(e, jnp.complex64),
        jnp.asarray(m, jnp.float32),
        jnp.asarray(v, jnp.float32),
        jnp.float32(8),
    )
    a = (q - np.outer(r, r.conj() @ q / np.vdot(r, r))) / np.linalg.norm(r)
    b = e / np.linalg.norm(r)
    running = v * np.sqrt(d) / np.linalg.norm(v)
    reg = np.diag(np.sqrt(running) + SETTINGS["eps"]) * SETTINGS["damping"]
    old = SETTINGS["mu"] * m
    corr = np.linalg.solve(
        (a.conj().T @ a).real + reg, (a.conj().T @ (-b - a @ old)).real
    )
    ref = old + corr
    step = ref * min(
        np.sqrt(SETTINGS["norm"]) * 8 / SETTINGS["warmup"] / np.linalg.norm(ref),
        CAP / np.linalg.norm(a @ ref),
    )
    for x, y in [
        (direction, ref),
        (var, SETTINGS["beta2"] * running + corr**2),
        (delta, step),
    ]:
        np.testing.assert_allclose(np.asarray(x), y, atol=2e-6, rtol=3e-4)
    return float(np.linalg.norm(np.asarray(direction) - ref) / np.linalg.norm(ref))
