"""Small checks that require neither training data nor a GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kspace_nqs import singlet
from kspace_nqs.hubbard import MomentumHubbard
from kspace_nqs.run import GLOBAL, build, estimate, main
from kspace_nqs.sampling import assert_sector, legal_descriptors

SMALL = dict(GLOBAL, embedding=8, hidden=8, heads=2, feedforward=16)
MODEL = MomentumHubbard((2, 2), 2, 2, U=4, tprime=0.2)
ROW = jnp.array([1, 0, 1, 0, 1, 0, 1, 0], jnp.int8)


def test_projector():
    choices = singlet.choices_from_ranks(2, 0, 6)
    block = np.array([1, 1, 0, 0, 0, 0, 1, 1], np.int8)
    targets = singlet.targets(block, choices)
    p = np.stack([singlet.coefficients(r, choices) for r in targets])
    np.testing.assert_allclose(p, p.T, atol=1.0e-13)
    np.testing.assert_allclose(p @ p, p, atol=1.0e-13)
    assert np.isclose(np.trace(p), 2)
    rng = np.random.default_rng(11)
    samples, w = singlet.random_targets(block[None], 10000, rng)
    observed = np.array([(w.ravel() * (samples == r).all(1)).mean() for r in targets])
    mask = abs(singlet.coefficients(block, choices)) < 0.3
    np.testing.assert_allclose(
        observed[mask], singlet.coefficients(block, choices)[mask], atol=0.012
    )


def test_legal_moves_are_reversible():
    def neighbors(row):
        d, v = legal_descriptors(jnp.asarray(row), MODEL)
        result = []
        for i, j, k, l in np.asarray(d)[np.asarray(v)]:
            y = np.array(row)
            y[[i, j]] = 0
            y[[k, l]] = 1
            result.append(y)
        return np.stack(result)

    nbr = neighbors(ROW)
    assert_sector(nbr, MODEL, (0, 0))
    assert len(nbr) == len(np.unique(nbr, axis=0))
    for y in nbr:
        assert np.any(np.all(neighbors(y) == np.array(ROW), axis=1))


def test_projected_march_and_estimator():
    assert singlet.validate_update() < 1e-4
    out = estimate([[2, 6], [2, 6]], [[1, 3], [1, 3]], 4)
    assert out["t_site"] == 0.5 and out["se_t_site"] == 0
    with pytest.raises(ValueError):
        estimate([[2, 6]], [[1, -1]], 4)


@pytest.mark.parametrize("mode,parameters", [("c1", 38), ("c2", 57)])
def test_transfer(mode, parameters):
    assert (
        build(mode, MomentumHubbard((6, 6), 18, 18), GLOBAL).kernel.num_weights
        == parameters
    )
    net = build(mode, MODEL, SMALL)
    p = net.initialize(jax.random.PRNGKey(22))

    def compare(x, y):
        np.testing.assert_allclose(
            x["sign"] * y["sign"].conj() * np.exp(x["logdet"] - y["logdet"]),
            1,
            atol=5e-5,
        )

    compare(net.apply(p, ROW), build("global", MODEL, SMALL).apply(p["network"], ROW))
    p["pair"] = jnp.linspace(-0.2, 0.15, net.kernel.num_weights)
    compare(net.apply(p, ROW), net.score_apply(p, ROW))


def test_energy_matches_fock_sum():
    # Generate every target independently, applying the four fermion operators in order.
    net = build("c2", MODEL, SMALL)
    p = net.initialize(jax.random.PRNGKey(3))
    p["pair"] = jnp.linspace(-0.1, 0.2, net.kernel.num_weights)
    row = np.array(ROW)
    occ = np.where(row)[0]
    total = np.tile(MODEL.dispersion, 2)[occ].sum()

    def amplitude(x):
        w = net.score_apply(p, jnp.asarray(x))
        return complex(w["sign"]) * np.exp(float(w["logdet"]))

    base = amplitude(row)
    for u in occ[:2]:
        for d in occ[2:]:
            for shift in MODEL.labels:
                up, down = (
                    (MODEL.labels[u] + shift) % 2,
                    (MODEL.labels[d - 4] - shift) % 2,
                )
                dest_u, dest_d = up @ [2, 1], 4 + down @ [2, 1]
                y = row.copy()
                sgn = 1
                for k in [u, d, dest_d, dest_u]:
                    if k in (dest_d, dest_u) and k not in (u, d) and y[k]:
                        break
                    sgn *= (-1) ** int(y[:k].sum())
                    y[k] ^= 1
                else:
                    total += MODEL.U / 4 * sgn * amplitude(y) / base
    v = net.local_energy(evaluation_batch=8, chain_chunk=1)(p, ROW[None])[0][0]
    np.testing.assert_allclose(v, total, rtol=1.0e-4, atol=1.0e-4)


def test_resume(tmp_path):
    common = [
        "original",
        "--size",
        "2",
        "--chains",
        "4",
        "--small",
        "--mh",
        "2",
        "--burn",
        "1",
        "--batch",
        "8",
    ]

    def run(label, steps, *args):
        folder = tmp_path / label
        main(common + ["--steps", str(steps), "--out", str(folder), *args])
        return folder / "latest.npz"

    initial = run("initial", 1)
    continued = run("continued", 1, "--resume", str(initial))
    continuous = run("continuous", 2)
    with np.load(continued) as x, np.load(continuous) as y:
        for k in x.files:
            np.testing.assert_array_equal(x[k], y[k])
