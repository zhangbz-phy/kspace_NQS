"""Original momentum NTB with sinusoidal positions and a sum of complex determinants."""

import jax
import jax.numpy as jnp

from .global_ntb import VMCNetwork
from .linear import init_linear_layer, linear_layer
from .trunk import norm

PAPER_ARCHITECTURE = dict(
    embedding=200,
    hidden=32,
    layers=2,
    heads=16,
    determinants=64,
    feedforward=128,
    layernorm_epsilon=1e-5,
)


def sinusoidal_positions(tokens, width):
    position = jnp.arange(tokens, dtype=jnp.float32)[:, None]
    dimensions = jnp.arange(width)
    angle = (
        position * jnp.exp(-jnp.log(10000.0) * (2 * (dimensions // 2) / width))[None, :]
    )
    return jnp.where(dimensions[None, :] % 2 == 0, jnp.sin(angle), jnp.cos(angle))


def initialize(key, model, architecture):
    embedding, hidden = architecture["embedding"], architecture["hidden"]
    tokens, particles = 2 * model.sites, model.n_up + model.n_down
    keys = iter(jax.random.split(key, 4 + architecture["layers"] * 4 + 8))
    params = dict(
        embedding=jax.random.normal(next(keys), (2, embedding)),
        input_projection=init_linear_layer(next(keys), embedding, hidden),
        layers=[],
    )

    def ln():
        return dict(scale=jnp.ones(hidden), bias=jnp.zeros(hidden))

    for _ in range(architecture["layers"]):
        params["layers"].append(
            dict(
                norm1=ln(),
                norm2=ln(),
                qkv=init_linear_layer(next(keys), hidden, 3 * hidden),
                attention_output=init_linear_layer(next(keys), hidden, hidden),
                ff1=init_linear_layer(next(keys), hidden, architecture["feedforward"]),
                ff2=init_linear_layer(next(keys), architecture["feedforward"], hidden),
            )
        )
    output = particles * architecture["determinants"]

    def head(k):
        return jax.vmap(lambda q: init_linear_layer(q, hidden, output))(
            jax.random.split(k, tokens)
        )

    params["real_head"] = head(next(keys))
    params["imag_head"] = head(next(keys))
    return params


def context(params, row, architecture):
    embedded = params["embedding"][row.astype(jnp.int32)]
    positions = sinusoidal_positions(len(row), architecture["embedding"])
    embedded = embedded + positions[: len(row)]
    hidden = linear_layer(embedded, **params["input_projection"])
    heads = architecture["heads"]
    for layer in params["layers"]:
        x = norm(hidden, layer["norm1"], architecture["layernorm_epsilon"])
        qkv = linear_layer(x, **layer["qkv"]).reshape(len(row), 3, heads, -1)
        q, k, v = (qkv[:, i].transpose(1, 0, 2) for i in range(3))
        weights = jax.nn.softmax(
            jnp.einsum("hnd,hmd->hnm", q, k) / jnp.sqrt(q.shape[-1]), axis=-1
        )
        attended = (
            jnp.einsum("hnm,hmd->hnd", weights, v)
            .transpose(1, 0, 2)
            .reshape(hidden.shape)
        )
        hidden = hidden + linear_layer(attended, **layer["attention_output"])
        x = norm(hidden, layer["norm2"], architecture["layernorm_epsilon"])
        hidden = hidden + linear_layer(
            jax.nn.gelu(linear_layer(x, **layer["ff1"])), **layer["ff2"]
        )
    return hidden


def determinant_sum(matrices):
    phases, logs = jnp.linalg.slogdet(matrices)
    shift = jax.lax.stop_gradient(jnp.max(logs))
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    value = jnp.sum(phases * jnp.exp(logs - shift))
    magnitude = jnp.abs(value)
    zero = jnp.asarray(0.0, dtype=value.dtype)
    return dict(
        sign=jnp.where(
            magnitude > 0, value / jnp.where(magnitude > 0, magnitude, 1.0), zero
        ),
        logdet=jnp.log(magnitude) + shift,
    )


class OriginalNTB(VMCNetwork):
    def __init__(self, model, architecture=None):
        self.model = model
        self.architecture = dict(architecture or PAPER_ARCHITECTURE)

    def initialize(self, key):
        return initialize(key, self.model, self.architecture)

    def prepare(self, p):
        return p

    def row_cache(self, p, row):
        return jnp.int32(0)

    def apply_move(self, p, row, cache, pair):
        return self.apply_prepared(p, row)

    def apply_prepared(self, p, row, cache=None):
        n = self.model.n_up + self.model.n_down
        occ = jnp.nonzero(row, size=n)[0]
        hidden = context(p, row, self.architecture)[occ]

        def project(head):
            values = jnp.einsum("nh,nho->no", hidden, head["w"][occ]) + head["b"][occ]
            return values.reshape(n, self.architecture["determinants"], n).transpose(
                1, 0, 2
            )

        return determinant_sum(
            jax.lax.complex(project(p["real_head"]), project(p["imag_head"]))
        )

    score_apply = apply_prepared
