"""Exact, streamed momentum-Fock Hubbard energy and Hamiltonian-independent MH.

Canonical modes are [up(k=0..N-1), down(k=0..N-1)]; k = nx*Ly+ny.
No gather capacity, connection dropping, or real-space operator reinterpretation.
"""

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class MomentumHubbard:
    shape: tuple
    n_up: int
    n_down: int
    t: float = 1.0
    tprime: float = 0.0
    U: float = 0.0
    mu: float = 0.0

    def __post_init__(self):
        if len(self.shape) != 2 or any(int(x) != x or x < 2 for x in self.shape):
            raise ValueError("Require two integer periodic lengths >= 2")
        if any(int(x) != x or not 0 < x < self.sites for x in (self.n_up, self.n_down)):
            raise ValueError("Each spin sector must be nonempty and nonfull")
        if not all(math.isfinite(x) for x in (self.t, self.tprime, self.U, self.mu)):
            raise ValueError("Nonfinite Hamiltonian coefficient")

    @property
    def sites(self):
        return math.prod(self.shape)

    @property
    def labels(self):
        return np.array(list(np.ndindex(*self.shape)), dtype=np.int32)

    @property
    def momenta(self):
        return 2 * np.pi * self.labels / np.asarray(self.shape)

    @property
    def dispersion(self):
        kx, ky = self.momenta.T
        return -2 * self.t * (np.cos(kx) + np.cos(ky)) - 4 * self.tprime * np.cos(
            kx
        ) * np.cos(ky)

    def add_table(self):
        labels = self.labels
        result = (labels[:, None] + labels[None, :]) % np.asarray(self.shape)
        return result[..., 0] * self.shape[1] + result[..., 1]


def total_momentum(data, model):
    """Integer modulo-L total momentum, not an imposed sector constraint."""
    occupation = data[..., : model.sites] + data[..., model.sites :]
    return (occupation @ jnp.asarray(model.labels)) % jnp.asarray(model.shape)


def legal_pair_descriptors(data, model):
    """All occupied up/down sources and nonzero q, including multiplicities."""
    n = model.sites
    up = jnp.nonzero(data[:n], size=model.n_up)[0]
    down = jnp.nonzero(data[n:], size=model.n_down)[0]
    sources_up = jnp.repeat(up, model.n_down * (n - 1))
    sources_down = jnp.tile(jnp.repeat(down, n - 1), model.n_up)
    q = jnp.tile(jnp.arange(1, n), model.n_up * model.n_down)
    add = jnp.asarray(model.add_table())
    negative = (-model.labels) % np.asarray(model.shape)
    negative = jnp.asarray(negative[:, 0] * model.shape[1] + negative[:, 1])
    target_up = add[sources_up, q]
    target_down = add[sources_down, negative[q]]
    legal = (data[target_up] == 0) & (data[n + target_down] == 0)
    descriptors = jnp.stack(
        (sources_up, sources_down + n, target_up, target_down + n), axis=-1
    )
    return descriptors, legal
