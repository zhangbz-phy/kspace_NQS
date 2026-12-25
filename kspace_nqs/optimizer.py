"""MinSR and MARCH for real parameters and complex wavefunctions."""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import cho_solve


def real_system(scores, energies):
    """scores has shape (B, 2, P), real-log and phase derivatives respectively."""
    n = scores.shape[0]
    centred = scores - scores.mean(axis=0, keepdims=True)
    a = centred.transpose(1, 0, 2).reshape(2 * n, -1) / jnp.sqrt(jnp.float32(n))
    difference = energies - energies.mean()
    b = jnp.concatenate((difference.real, difference.imag)) / jnp.sqrt(jnp.float32(n))
    return a, b


def solve_minsr(a, b, *, relative_shift=1e-3, absolute_shift=1e-4):
    """Dual solve; scalar normalisation improves the FP32 Cholesky conditioning."""
    kernel = a @ a.T
    kernel = (kernel + kernel.T) * jnp.float32(0.5)
    scale = jnp.maximum(jnp.mean(jnp.diag(kernel)), jnp.float32(1e-8))
    shift = jnp.maximum(
        jnp.float32(absolute_shift), jnp.float32(relative_shift) * scale
    )
    system = kernel / scale + (shift / scale) * jnp.eye(len(b), dtype=jnp.float32)
    factor = jnp.linalg.cholesky(system)
    solution = cho_solve((factor, True), b / scale)
    direction = a.T @ solution
    tangent = a @ direction
    residual = jnp.linalg.norm(system @ solution - b / scale) / jnp.maximum(
        jnp.linalg.norm(b / scale), jnp.float32(1e-20)
    )
    return direction, dict(
        sr_shift=shift,
        sr_kernel_scale=scale,
        sr_residual=residual,
        sr_metric_direction_norm=jnp.linalg.norm(tangent),
        sr_force_dot_direction=jnp.vdot(b, tangent).real,
        direction_norm=jnp.linalg.norm(direction),
        gradient_norm=2 * jnp.linalg.norm(a.T @ b),
    )


def make_minsr(
    network,
    initial_params,
    *,
    steps=5000,
    initial_lr=0.05,
    final_lr=0.005,
    relative_shift=1e-3,
    absolute_shift=1e-4,
    metric_step_max=0.1,
    jacobian_chunk=16,
):
    _, unravel = ravel_pytree(initial_params)

    def log_pair(theta, row):
        wave = network(unravel(theta), row)
        return jnp.stack((wave["logdet"], jnp.angle(wave["sign"])))

    score_one = jax.jacrev(log_pair, argnums=0)

    def scores(params, rows):
        theta, _ = ravel_pytree(params)
        return jax.lax.map(
            lambda row: score_one(theta, row),
            rows,
            batch_size=min(jacobian_chunk, len(rows)),
        )

    def update(params, count, rows, energies):
        theta, _ = ravel_pytree(params)
        a, b = real_system(scores(params, rows), energies)
        direction, info = solve_minsr(
            a, b, relative_shift=relative_shift, absolute_shift=absolute_shift
        )
        fraction = jnp.minimum(count.astype(jnp.float32) / jnp.float32(steps), 1.0)
        rate = final_lr + 0.5 * (initial_lr - final_lr) * (
            1 + jnp.cos(jnp.pi * fraction)
        )
        effective = jnp.minimum(
            rate,
            metric_step_max
            / jnp.maximum(info["sr_metric_direction_norm"], jnp.float32(1e-20)),
        )
        delta = -effective * direction
        info.update(
            learning_rate=rate,
            effective_learning_rate=effective,
            sr_metric_step=effective * info["sr_metric_direction_norm"],
            update_norm=jnp.linalg.norm(delta),
            sr_count=count + 1,
        )
        return unravel(theta + delta), count + 1, info

    return jax.jit(update), jax.jit(scores)


def gram(a, feature_block=4096):
    n, features = a.shape
    width = min(feature_block, features)
    full, tail = divmod(features, width)
    initial = jnp.zeros((n, n), dtype=jnp.float32)

    def accumulate(i, state):
        total, correction = state
        part = jax.lax.dynamic_slice(a, (0, i * width), (n, width))
        product = jnp.matmul(part, part.T, precision=jax.lax.Precision.HIGHEST)
        adjusted = product - correction
        updated = jax.lax.optimization_barrier(total + adjusted)
        correction = (updated - total) - adjusted
        return updated, correction

    total, correction = jax.lax.fori_loop(0, full, accumulate, (initial, initial))
    if tail:
        part = a[:, full * width :]
        total = total + (
            jnp.matmul(part, part.T, precision=jax.lax.Precision.HIGHEST) - correction
        )
    return (total + total.T) * jnp.float32(0.5)


def forward(a, direction, feature_block=4096):
    """Compensate the same long contraction when checking the primal equation."""
    n, features = a.shape
    width = min(feature_block, features)
    full, tail = divmod(features, width)
    zero = jnp.zeros(n, jnp.float32)

    def accumulate(i, state):
        total, correction = state
        part = jax.lax.dynamic_slice(a, (0, i * width), (n, width))
        vector = jax.lax.dynamic_slice(direction, (i * width,), (width,))
        adjusted = part @ vector - correction
        updated = jax.lax.optimization_barrier(total + adjusted)
        return updated, (updated - total) - adjusted

    total, correction = jax.lax.fori_loop(0, full, accumulate, (zero, zero))
    if tail:
        total = total + (a[:, full * width :] @ direction[full * width :] - correction)
    return total


def solve(a, b, relative_shift=0.001, absolute_shift=0.0001):
    kernel = gram(a)
    scale = jnp.maximum(jnp.mean(jnp.diag(kernel)), 1e-8)
    shift = jnp.maximum(
        jnp.float32(absolute_shift), jnp.float32(relative_shift) * scale
    )
    identity = jnp.eye(len(b), dtype=jnp.float32)
    system = kernel / scale + shift / scale * identity
    y = cho_solve((jnp.linalg.cholesky(system), True), b / scale)
    direction = a.T @ y
    dual_residual = jnp.linalg.norm(system @ y - b / scale) / jnp.maximum(
        jnp.linalg.norm(b / scale), 1e-20
    )
    force = a.T @ b
    force_norm = jnp.maximum(jnp.linalg.norm(force), 1e-20)
    pre_shift = 2 * shift
    factor = jnp.linalg.cholesky(kernel / scale + pre_shift / scale * identity)

    def metric(x):
        return a.T @ forward(a, x) + shift * x

    def precondition(r):
        projected = forward(a, r)
        value = cho_solve((factor, True), projected / scale)
        z = (r - a.T @ value) / pre_shift
        # A roundoff failure in the preconditioner must not corrupt the target solve.
        good = jnp.all(jnp.isfinite(z)) & (jnp.vdot(r, z).real > 0)
        return jnp.where(good, z, r / pre_shift)

    residual = force - metric(direction)
    z = precondition(residual)
    rz = jnp.vdot(residual, z).real

    def body(state):
        d, r, search, rz, norm2, count = state
        product = metric(search)
        alpha = rz / jnp.maximum(jnp.vdot(search, product).real, 1e-30)
        d = d + alpha * search
        # Recompute rather than relying on a recursive residual in FP32.
        r = force - metric(d)
        z = precondition(r)
        new_rz = jnp.vdot(r, z).real
        search = z + new_rz / jnp.maximum(rz, 1e-30) * search
        return d, r, search, new_rz, jnp.vdot(r, r).real, count + 1

    direction, _, _, _, _, count = jax.lax.while_loop(
        lambda s: (s[4] > 1e-8 * force_norm**2) & (s[5] < 64),
        body,
        (direction, residual, z, rz, jnp.vdot(residual, residual).real, jnp.int32(0)),
    )
    tangent = forward(a, direction)
    true_residual = jnp.linalg.norm(metric(direction) - force) / force_norm
    return direction, dict(
        sr_shift=shift,
        sr_kernel_scale=scale,
        sr_residual=dual_residual,
        sr_primal_residual=true_residual,
        sr_refinements=count,
        sr_metric_direction_norm=jnp.linalg.norm(tangent),
        sr_force_dot_direction=jnp.vdot(b, tangent).real,
        direction_norm=jnp.linalg.norm(direction),
        gradient_norm=2 * force_norm,
    )


def march_step(
    a,
    b,
    momentum,
    variance,
    t,
    *,
    mu=0.95,
    damping=0.01,
    eps=0.001,
    beta2=0.995,
    norm=0.002,
    lr_start=0.0,
    lr0=8000.0,
    warmup=20.0,
    sample_root=None,
):
    running = (
        variance
        / jnp.maximum(jnp.linalg.norm(variance), 1e-30)
        * jnp.sqrt(jnp.float32(variance.size))
    )
    diagonal = 1 / (jnp.sqrt(running) + jnp.float32(eps))
    root = jnp.sqrt(diagonal)
    weighted = a * root[None, :]
    decayed = jnp.float32(mu) * momentum
    residual = -b - forward(a, decayed)
    # Explicitly remove the two numerical sample means as in exact native algebra.
    residual = residual.reshape(2, -1)
    if sample_root is None:
        residual = residual - residual.mean(1, keepdims=True)
    else:
        residual = residual - (residual @ sample_root)[:, None] * sample_root[None, :]
    residual = residual.reshape(-1)
    correction_white, info = solve(
        weighted, residual, relative_shift=0.0, absolute_shift=damping
    )
    correction = root * correction_white
    direction = correction + decayed
    next_variance = jnp.float32(beta2) * running + correction**2
    magnitude = jnp.linalg.norm(direction)
    schedule = jnp.minimum(
        1 / (1 + jnp.maximum(t - lr_start, 0) / lr0), t / warmup
    ) * jnp.sqrt(jnp.float32(norm))
    effective = schedule / jnp.maximum(magnitude, 1e-30)
    delta = effective * direction
    tangent = forward(a, direction)
    info.update(
        learning_rate=schedule,
        effective_learning_rate=effective,
        direction_norm=magnitude,
        update_norm=jnp.linalg.norm(delta),
        sr_metric_step=effective * jnp.linalg.norm(tangent),
        sr_metric_direction_norm=jnp.linalg.norm(tangent),
        sr_force_dot_direction=-jnp.vdot(b, tangent).real,
        march_momentum_norm=jnp.linalg.norm(direction),
        march_variance_norm=jnp.linalg.norm(next_variance),
    )
    return delta, direction, next_variance, info
