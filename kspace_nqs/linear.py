"""Linear layers extracted from LaQX (MIT, Copyright 2026 ByteDance Ltd.).
See LICENSE-LaQX.txt at the repository root.
"""

import jax
import jax.numpy as jnp


def init_linear_layer(
    key, in_dim, out_dim, include_bias: bool = True, use_zeros: bool = False
):
    key1, key2 = jax.random.split(key)
    weight = jax.random.normal(key1, shape=(in_dim, out_dim)) / jnp.sqrt(float(in_dim))
    if use_zeros:
        weight = jnp.zeros((in_dim, out_dim))
    if include_bias:
        bias = jax.random.normal(key2, shape=(out_dim,))
        return {"w": weight, "b": bias}
    else:
        return {"w": weight}


def linear_layer(x, w, b=None):
    y = jnp.dot(x, w)
    return y + b if b is not None else y
