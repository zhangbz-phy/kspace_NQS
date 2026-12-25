"""Source-dependent single-pair transfer on the full complex orbital table."""

import jax
import jax.numpy as jnp
import numpy as np

from . import trunk as original
from .global_ntb import GlobalKernel32, GlobalNTB


def harmonics(momenta, order, include_zero=False):
    """C4v orbit sums. Append the optional constant to preserve checkpoint order."""
    x, y = np.asarray(momenta).T
    modes = [(m, n) for m in range(1, order + 1) for n in range(m + 1)]

    def form(m, n):
        value = np.cos(m * x) * np.cos(n * y)
        if m != n:
            value += np.cos(n * x) * np.cos(m * y)
        return value

    forms = np.stack([form(*mode) for mode in modes])
    if np.linalg.matrix_rank(np.vstack([np.ones(len(x)), forms])) != len(modes) + 1:
        raise ValueError("Aliased or dependent Fourier modes on this grid")
    if include_zero:
        modes.append((0, 0))
        forms = np.vstack([forms, np.ones(len(x))])
    return modes, forms


class SourceKernel(GlobalKernel32):
    def __init__(self, model, architecture, mode):
        super().__init__(model, architecture)
        if mode not in ("c1", "c2") or model.n_up != model.n_down or model.t == 0:
            raise ValueError("Require C1/C2, balanced spins and nonzero t")
        if architecture["determinants"] != 1 or architecture["layers"] < 2:
            raise ValueError(
                "Transfer models need one head per image and at least two layers"
            )
        self.n, self.m = model.sites, model.n_up
        add = np.asarray(model.add_table())
        self.add = jnp.asarray(add, jnp.int32)
        self.sub = self.add[:, np.argmin(add, axis=1)]
        self.modes, forms = harmonics(model.momenta, min(3, model.shape[0] // 2), True)
        self.forms = jnp.asarray(forms, jnp.float32)
        self.width = 2 * len(self.modes) - 1
        self.num_weights = self.width * (2 if mode == "c1" else 3)
        self.fixed = jnp.stack([self.forms[0], 2 * self.forms[1]], axis=1)
        if mode == "c1":
            self.fixed = (
                self.fixed[:, :1] + (model.tprime / model.t) * self.fixed[:, 1:]
            )

    def table(self, prepared, row, statistics=None):
        # Empty tokens are required as replacement rows in the same context.
        if statistics is None:
            statistics = self.row_cache(prepared, row)
        h = self.finish_first(prepared, row, statistics)
        a = self.architecture
        for i, layer in enumerate(prepared["params"]["layers"][1:], 1):
            x = original.norm(h, layer["norm1"], a["layernorm_epsilon"])
            qkv = original.linear_layer(x, **layer["qkv"]).reshape(
                len(row), 3, a["heads"], -1
            )
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))
            logits = (q @ k.swapaxes(-1, -2)) / jnp.sqrt(q.shape[-1]) + prepared[
                "biases"
            ][i]
            attended = (
                (jax.nn.softmax(logits, axis=-1) @ v)
                .transpose(1, 0, 2)
                .reshape(h.shape)
            )
            h = h + original.linear_layer(attended, **layer["attention_output"])
            x = original.norm(h, layer["norm2"], a["layernorm_epsilon"])
            h = h + original.linear_layer(
                jax.nn.gelu(original.linear_layer(x, **layer["ff1"])), **layer["ff2"]
            )
        out = (
            jnp.einsum("th,tho->to", h, prepared["head_weights"])
            + prepared["head_bias"]
        )
        out = out.reshape(len(row), len(self.active), 2, 2 * self.m).transpose(
            1, 0, 2, 3
        )
        table = jax.lax.complex(out[:, :, 0], out[:, :, 1])
        return table

    def project_source(self, table, row, c, raw=False):
        m, n = self.m, self.n
        occ = jnp.nonzero(row, size=2 * m)[0]
        a, b = occ[:m], occ[m:] - n
        mat = table[:, occ, :]
        phase, log = jnp.linalg.slogdet(mat)
        anchor = jax.lax.stop_gradient(log.max())
        det = phase * jnp.exp(log - anchor) * self.tables["irrep_weight"][self.active]
        # Ratio of two row replacements is the 2x2 minor of R. Enforce the
        # occupied identity block exactly so forbidden same-spin moves cancel.
        R = (
            (table @ jnp.linalg.inv(mat))
            .at[:, occ, :]
            .set(jnp.eye(2 * m, dtype=table.dtype))
        )
        i = jnp.arange(m)
        j = m + i
        t = n + self.sub[a].T
        u = self.add[b].T
        up = self.add[a].T
        down = n + self.sub[b].T
        x, y = R[:, t, i], R[:, u, j]
        z, v = R[:, up, i], R[:, down, j]
        # Marginalize the minors once over each source leg. No rank/channel
        # dimension on the 8 x N x m x m tensor, for either source feature.
        feat = self.fixed[occ % self.n]

        def reduce(left, right, A, B):
            cross = A * B.swapaxes(-1, -2)
            l = left * right.sum(-1, keepdims=True) - cross.sum(-1)
            r = right * left.sum(-1, keepdims=True) - cross.sum(-2)
            l = jnp.einsum("g,gqi->qi", det, l)
            r = jnp.einsum("g,gqi->qi", det, r)
            return jnp.concatenate(
                [l.sum(1, keepdims=True), 0.5 * (l @ feat[:m] + r @ feat[m:])], axis=1
            )

        q = reduce(x, y, R[:, t, m:], R[:, u, :m])
        # Reindex the sum by p=k_down+q-k_up. Swapping the row slots costs a sign.
        p = -reduce(z, v, R[:, up, m:], R[:, down, :m])
        values = jnp.concatenate([self.forms @ q, self.forms[:-1] @ p], axis=0)

        amp = det.sum() + jnp.sum(values.T * c.reshape(-1, self.width))
        # Differentiate the complex sum directly for the singlet adjoint force.
        if raw:
            return amp, anchor
        mag = abs(amp)
        return dict(
            sign=amp / jnp.where(mag > 0, mag, 1.0), logdet=jnp.log(mag) + anchor
        )

    def apply_prepared(self, prepared, row, statistics=None):
        return self.project_source(
            self.table(prepared, row, statistics), row, prepared["pair"]
        )


class SourcePair(GlobalNTB):
    gain = 0.04

    def __init__(self, model, architecture, mode):
        self.model, self.architecture = model, dict(architecture)
        self.kernel = SourceKernel(model, architecture, mode)
        self.mode = mode

    def initialize(self, key):
        return self.start(super().initialize(key))

    def start(self, network):
        return dict(
            network=network, pair=jnp.zeros(self.kernel.num_weights, jnp.float32)
        )

    def prepare(self, p):
        return dict(self.kernel.prepare(p["network"]), pair=self.gain * p["pair"])

    def score_apply(self, p, row, raw=False):
        t = self.kernel.tables
        h = original.context(p["network"], row, t, self.architecture)
        table = jax.vmap(
            lambda index: original.occupied_rows(
                p["network"], h, index, t, self.architecture
            )
        )(t["permutation"])[:, 0]
        return self.kernel.project_source(table, row, self.gain * p["pair"], raw=raw)
