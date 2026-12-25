"""Portable training and frozen measurement entry point. Checkpoints contain no pickle."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from . import singlet
from .global_ntb import GlobalNTB
from .hubbard import MomentumHubbard
from .optimizer import make_minsr, march_step, real_system
from .original import PAPER_ARCHITECTURE, OriginalNTB
from .sampling import assert_sector, make_rejection_draw
from .transfer import SourcePair

T_MEV = 2.642184
GLOBAL = dict(
    embedding=200,
    hidden=64,
    layers=2,
    heads=16,
    feedforward=256,
    determinants=1,
    layernorm_epsilon=1e-5,
    position_hidden=32,
    bias_hidden=32,
)


def build(name, model, arch):
    if name == "original":
        return OriginalNTB(model, arch)
    if name == "global":
        return GlobalNTB(model, arch)
    return SourcePair(model, arch, name)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("original", "global", "c1", "c2"))
    cli.add_argument("--size", type=int, default=6)
    cli.add_argument("--u", type=float, default=23.99363030955439, help="U/t")
    cli.add_argument("--tp", type=float, default=0.7069182207891135, help="t prime / t")
    cli.add_argument("--chains", type=int, default=128)
    cli.add_argument("--mh", type=int, default=32)
    cli.add_argument(
        "--burn", type=int, default=32, help="Number of MH blocks before recording"
    )
    cli.add_argument("--steps", type=int, default=0, help="Additional MARCH updates")
    cli.add_argument(
        "--blocks", type=int, default=0, help="Frozen measurement blocks after training"
    )
    cli.add_argument(
        "--freeze-burn", type=int, default=0, help="Extra MH blocks before measuring"
    )
    cli.add_argument("--seed", type=int, default=1234)
    cli.add_argument(
        "--batch", type=int, default=128, help="Hamiltonian candidate batch size"
    )
    cli.add_argument("--singlet", action="store_true", help="Enable P0 for C1 or C2")
    cli.add_argument(
        "--reference",
        type=float,
        help="Frozen singlet energy in t per site for projected updates",
    )
    cli.add_argument(
        "--budget",
        type=int,
        default=192,
        help="Adaptive projection budget during training",
    )
    cli.add_argument(
        "--draws",
        type=int,
        default=768,
        help="Spin targets per stochastic sector and replica for measurement",
    )
    cli.add_argument("--replicas", type=int, default=4)
    cli.add_argument(
        "--small", action="store_true", help="Small network for smoke tests"
    )
    cli.add_argument("--save-every", type=int, default=10)
    cli.add_argument(
        "--out", type=Path, help="Write latest.npz and metrics.jsonl in a new directory"
    )
    start = cli.add_mutually_exclusive_group()
    start.add_argument(
        "--resume", type=Path, help="Restore optimizer, walkers and random streams"
    )
    start.add_argument(
        "--init",
        type=Path,
        help="Import matching weights only, optionally from global into C1/C2",
    )
    return cli


def save(path, cfg, p, m, v, step, rows, key, rng):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            config=json.dumps(cfg),
            params=np.asarray(ravel_pytree(p)[0]),
            momentum=np.asarray(m),
            variance=np.asarray(v),
            step=step,
            rows=np.asarray(rows),
            key=np.asarray(key),
            rng=json.dumps(rng.bit_generator.state),
        )
    tmp.replace(path)


def load(path, cfg, net, p, resume):
    with np.load(path, allow_pickle=False) as z:
        old = json.loads(str(z["config"]))
        if resume and old != cfg:
            raise ValueError(
                "Resume needs matching model, sampler, optimizer and projection settings"
            )
        if any(old[k] != cfg[k] for k in ("size", "architecture", "u", "tp")):
            raise ValueError("Incompatible Hamiltonian or architecture")
        parent = old["model"] == "global" and cfg["model"] in ("c1", "c2")
        if old["model"] != cfg["model"] and not parent:
            raise ValueError("Incompatible network")
        flat, unpack = ravel_pytree(p["network"] if parent else p)
        if flat.shape != z["params"].shape:
            raise ValueError("Invalid parameter count")
        params = unpack(jnp.asarray(z["params"]))
        if parent:
            params = net.start(params)
        state = None
        if resume:
            state = (
                *[jnp.asarray(z[k]) for k in ("momentum", "variance", "rows", "key")],
                int(z["step"]),
                json.loads(str(z["rng"])),
            )
        return params, state


def estimate(numerators, denominators, sites):
    top = np.array(numerators).real
    bottom = np.array(denominators).real
    norm = bottom.mean()
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Nonpositive weight. Increase frozen samples or spin draws.")
    value = top.mean() / norm / sites
    # Aggregate time within each chain before estimating the between-chain error.
    influence = ((top / sites - value * bottom) / norm).mean(axis=0)
    se = influence.std(ddof=1) / np.sqrt(len(influence))
    return dict(
        mev_site=value * T_MEV,
        se_mev_site=se * T_MEV,
        t_site=value,
        se_t_site=se,
        weight=norm,
        samples=top.size,
    )


def main(argv=None):
    cli = parser()
    a = cli.parse_args(argv)
    if a.size < 2 or a.size % 2 or a.chains < 2:
        cli.error("Use an even square size and at least two chains")
    if min(a.steps, a.burn, a.freeze_burn, a.blocks) < 0 or not (a.steps or a.blocks):
        cli.error("Supply positive --steps or --blocks")
    if min(a.mh, a.batch, a.budget, a.draws, a.replicas, a.save_every) < 1:
        cli.error("Counts and budgets must be positive")
    if a.singlet and a.model not in ("c1", "c2"):
        cli.error("Use C1 or C2 for --singlet")
    if a.singlet and a.steps and (a.reference is None or not np.isfinite(a.reference)):
        cli.error(
            "Measure with --singlet --blocks first, then pass its t_site as --reference"
        )
    if a.steps and not a.out:
        cli.error("Training requires --out")
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    n = a.size**2
    model = MomentumHubbard((a.size, a.size), n // 2, n // 2, U=a.u, tprime=a.tp)
    arch = dict(PAPER_ARCHITECTURE if a.model == "original" else GLOBAL)
    if a.small:
        arch.update(embedding=8, hidden=8, heads=2, feedforward=16, determinants=1)
    cfg = dict(
        size=a.size,
        u=a.u,
        tp=a.tp,
        model=a.model,
        architecture=arch,
        chains=a.chains,
        mh=a.mh,
        singlet=a.singlet,
        budget=a.budget,
        reference=a.reference,
        settings=singlet.SETTINGS,
    )
    net = build(a.model, model, arch)
    key, init, walk = jax.random.split(jax.random.PRNGKey(a.seed), 3)
    rng = np.random.default_rng(a.seed)
    p = net.initialize(init)
    state = None
    if a.resume or a.init:
        p, state = load(a.resume or a.init, cfg, net, p, bool(a.resume))
    theta, unpack = ravel_pytree(p)
    if state is None:
        rows = jax.jit(jax.vmap(make_rejection_draw(model, (0, 0))))(
            jax.random.split(walk, a.chains)
        )
        m, v, count = jnp.zeros_like(theta), jnp.ones_like(theta), 0
    else:
        m, v, rows, key, count, rng.bit_generator.state = state
    assert_sector(rows, model, (0, 0))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
        (a.out / "config.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf8"
        )

    def log(**data):
        line = json.dumps(data, allow_nan=False)
        print(line, flush=True)
        if a.out:
            with (a.out / "metrics.jsonl").open("a", encoding="utf8") as f:
                f.write(line + "\n")

    log(model=a.model, parameters=int(theta.size), singlet=a.singlet, start=count)
    sample = jax.jit(net.sampler(steps=a.mh, chunk=32))
    energy = jax.jit(net.local_energy(evaluation_batch=a.batch, chain_chunk=2))

    @jax.jit
    def forward(p, x):
        return jax.vmap(net.apply_prepared, in_axes=(None, 0))(net.prepare(p), x)

    def advance():
        nonlocal key, rows
        key, k = jax.random.split(key)
        rows, info = sample(p, rows, jax.random.split(k, len(rows)))
        return info["pmove"].mean()

    for _ in range(0 if a.resume else a.burn):
        advance()
    if a.steps and a.singlet:
        scores = singlet.make_scores(net, p, budget=a.budget)
    elif a.steps:
        _, scores = make_minsr(net.score_apply, p, jacobian_chunk=4)

        @jax.jit
        def unprojected(p, rows, e, m, v, t):
            A, b = real_system(scores(p, rows), e - e[0])
            d, m, v, info = march_step(A, b, m, v, t, **singlet.SETTINGS)
            cap = jnp.minimum(1.0, 0.015 / jnp.maximum(info["sr_metric_step"], 1.0e-12))
            return (
                d * cap,
                m,
                v,
                dict(
                    residual=info["sr_primal_residual"],
                    metric_step=cap * info["sr_metric_step"],
                ),
            )

    for i in range(a.steps):
        acc = advance()
        e = energy(p, rows)[0]
        count += 1
        if a.singlet:
            ref = a.reference * n
            x, owners, weights, _ = singlet.draw_terms(
                np.asarray(rows), np.asarray(e), ref, rng, budget=a.budget
            )
            q, r = scores(p, x, owners, weights, forward(p, rows))
            d, m, v, info = singlet.update(q, r, e - ref, m, v, jnp.float32(count))
        else:
            d, m, v, info = unprojected(p, rows, e, m, v, jnp.float32(count))
        residual = float(info["residual"])
        if (
            not np.isfinite(residual)
            or residual > 0.003
            or not bool(jnp.all(jnp.isfinite(d)))
        ):
            raise FloatingPointError("Invalid MARCH step")
        p = unpack(ravel_pytree(p)[0] + d)
        log(
            step=count,
            acceptance=float(acc),
            source_t_site=float(e.real.mean() / n),
            metric_step=float(info["metric_step"]),
            residual=residual,
        )
        if count % a.save_every == 0 or i + 1 == a.steps:
            assert_sector(rows, model, (0, 0))
            save(a.out / "latest.npz", cfg, p, m, v, count, rows, key, rng)
    if not a.blocks:
        return
    for _ in range(a.freeze_burn):
        advance()
    top = []
    bottom = []
    for _ in range(a.blocks):
        advance()
        e = np.asarray(energy(p, rows)[0], complex)
        r = np.ones(len(rows))
        if a.singlet:
            wave = forward(p, rows)
            replicas, _ = singlet.batch_ratios(
                np.asarray(rows),
                wave,
                lambda x: forward(p, jnp.asarray(x)),
                rng,
                count=a.draws,
                replicas=a.replicas,
                batch=a.batch,
            )
            r = replicas.mean(1)
        top.append(r.conj() * e)
        bottom.append(r.real)
    log(frozen=estimate(top, bottom, n))


if __name__ == "__main__":
    main()
