"""Exact binary first-layer cache with full global attention in later layers."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from . import trunk as original
from .hubbard import legal_pair_descriptors
from .sampling import make_sampler


def _linear(x, layer):
    result = jnp.dot(x, layer["w"], precision=jax.lax.Precision.HIGHEST)
    return result + layer["b"] if "b" in layer else result


class GlobalKernel32:
    def __init__(self, model, architecture):
        self.model, self.architecture = model, dict(architecture)
        self.tables = original.token_tables(model, irrep="B1")
        self.dtype = jnp.float32
        self.active = np.flatnonzero(np.asarray(self.tables["irrep_weight"]))

    def prepare(self, params):
        p = jax.tree_util.tree_map(lambda x: x.astype(self.dtype), params)
        t, a = self.tables, self.architecture
        tables = dict(t, uv_orbit=t["uv_orbit"].astype(self.dtype))
        embedded = (
            p["token_embedding"][None]
            + original.position_embedding(p, tables, a)[:, None]
            + p["spin_embedding"][t["spin"]][:, None]
        )
        hidden = _linear(embedded, p["input_projection"])
        layer = p["layers"][0]
        x = original.norm(hidden, layer["norm1"], a["layernorm_epsilon"])
        qkv = _linear(x, layer["qkv"]).reshape(t["tokens"], 2, 3, a["heads"], -1)
        q, k, v = (qkv[:, :, i] for i in range(3))
        biases = [
            original.attention_bias(p, layer, tables).astype(self.dtype)
            for layer in p["layers"]
        ]
        # (query, query occupation, head, key, key occupation)
        logits = jnp.einsum(
            "iahd,jbhd->iahjb", q, k, precision=jax.lax.Precision.HIGHEST
        )
        logits = logits / jnp.sqrt(jnp.asarray(q.shape[-1], self.dtype))
        logits = logits + biases[0].transpose(1, 0, 2)[:, None, :, :, None]
        shift = jax.lax.stop_gradient(jnp.max(logits, axis=(-2, -1), keepdims=True))
        exponential = jnp.exp(logits - shift)
        numerator = exponential[..., None] * v.transpose(2, 0, 1, 3)[None, None]
        kernel = jnp.concatenate((exponential[..., None], numerator), axis=-1)
        base = jnp.sum(kernel[..., 0, :], axis=-2)
        delta = kernel[..., 1, :] - kernel[..., 0, :]
        prepared = dict(params=p, hidden=hidden, base=base, delta=delta, biases=biases)
        # Pack all group/determinant/output columns once per parameter set.
        # Under vmap, candidate rows become GEMM's M dimension and token is
        # the batch dimension. This avoids gathering a full head-weight
        # tensor separately for every candidate configuration.
        permutation = t["permutation"][self.active]
        weights = jnp.concatenate(
            (p["real_head"]["w"][permutation], p["imag_head"]["w"][permutation]),
            axis=-1,
        )
        bias = jnp.concatenate(
            (p["real_head"]["b"][permutation], p["imag_head"]["b"][permutation]),
            axis=-1,
        )
        prepared["head_weights"] = weights.transpose(1, 2, 0, 3).reshape(
            t["tokens"], a["hidden"], -1
        )
        prepared["head_bias"] = bias.transpose(1, 0, 2).reshape(t["tokens"], -1)
        return prepared

    def row_cache(self, prepared, row):
        return prepared["base"] + jnp.einsum(
            "iahjc,j->iahc",
            prepared["delta"],
            row.astype(self.dtype),
            precision=jax.lax.Precision.HIGHEST,
        )

    def finish_first(self, prepared, row, statistics):
        a, t, p = self.architecture, self.tables, prepared["params"]
        layer = p["layers"][0]
        token = jnp.arange(t["tokens"])
        selected = statistics[token, row.astype(jnp.int32)]
        attended = (selected[..., 1:] / selected[..., :1]).reshape(t["tokens"], -1)
        hidden = prepared["hidden"][token, row.astype(jnp.int32)]
        if len(p["layers"]) == 1:
            occupied = jnp.nonzero(row, size=t["particles"])[0]
            hidden, attended = hidden[occupied], attended[occupied]
        hidden = hidden + _linear(attended, layer["attention_output"])
        x = original.norm(hidden, layer["norm2"], a["layernorm_epsilon"])
        return hidden + _linear(jax.nn.gelu(_linear(x, layer["ff1"])), layer["ff2"])

    def hidden(self, prepared, row, statistics):
        a, t, p = self.architecture, self.tables, prepared["params"]
        occupied = jnp.nonzero(row, size=t["particles"])[0]
        hidden = self.finish_first(prepared, row, statistics)
        for i, layer in enumerate(p["layers"][1:], start=1):
            x = original.norm(hidden, layer["norm1"], a["layernorm_epsilon"])
            qkv = _linear(x, layer["qkv"]).reshape(t["tokens"], 3, a["heads"], -1)
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))
            final = i == len(p["layers"]) - 1
            if final:
                q, hidden = q[:, occupied], hidden[occupied]
            bias = (
                prepared["biases"][i][:, occupied] if final else prepared["biases"][i]
            )
            logits = sum(q[..., j, None] * k[:, None, :, j] for j in range(q.shape[-1]))
            logits = logits / jnp.sqrt(jnp.asarray(q.shape[-1], self.dtype)) + bias
            numerator = jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True))
            denominator = jnp.sum(numerator, axis=-1)
            attended = jnp.stack(
                [
                    jnp.sum(numerator * v[:, None, :, j], axis=-1) / denominator
                    for j in range(v.shape[-1])
                ],
                axis=-1,
            )
            attended = attended.transpose(1, 0, 2).reshape(hidden.shape)
            hidden = hidden + _linear(attended, layer["attention_output"])
            x = original.norm(hidden, layer["norm2"], a["layernorm_epsilon"])
            hidden = hidden + _linear(
                jax.nn.gelu(_linear(x, layer["ff1"])), layer["ff2"]
            )
        return hidden, occupied

    def determinants(self, matrices):
        t = self.tables
        phases, logs = jnp.linalg.slogdet(matrices)
        shift = jax.lax.stop_gradient(jnp.max(logs))
        shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
        weights = t["irrep_weight"][self.active, None]
        value = jnp.sum(weights * phases * jnp.exp(logs - shift))
        magnitude = jnp.abs(value)
        return dict(
            sign=value / jnp.where(magnitude > 0, magnitude, 1.0),
            logdet=jnp.log(magnitude) + shift,
        )

    def apply_move(self, prepared, row, statistics, pair):
        delta = prepared["delta"]
        # Existing row statistics belong to the original configuration. Legal
        # Hubbard moves remove pair[:2], fill pair[2:], with four distinct modes.
        change = (
            delta[..., pair[2], :]
            + delta[..., pair[3], :]
            - delta[..., pair[0], :]
            - delta[..., pair[1], :]
        )
        return self.apply_prepared(prepared, row, statistics + change)

    def apply_prepared(self, prepared, row, statistics=None):
        if statistics is None:
            statistics = self.row_cache(prepared, row)
        hidden, occupied = self.hidden(prepared, row, statistics)
        t, a = self.tables, self.architecture
        padded = (
            jnp.zeros((t["tokens"], a["hidden"]), jnp.float32).at[occupied].set(hidden)
        )
        output = (
            jnp.einsum(
                "th,tho->to",
                padded,
                prepared["head_weights"],
                precision=jax.lax.Precision.HIGHEST,
            )
            + prepared["head_bias"]
        )
        output = (
            output[occupied]
            .reshape(
                t["particles"], len(self.active), 2, a["determinants"], t["particles"]
            )
            .transpose(1, 3, 0, 4, 2)
        )
        return self.determinants(jax.lax.complex(output[..., 0], output[..., 1]))


class VMCNetwork:
    """Shared sampler and full Hubbard local energy, batched over legal moves."""

    def apply(self, params, row, cache=None):
        return self.apply_prepared(self.prepare(params), row)

    def sampler(self, steps, chunk=32):

        body = make_sampler(
            self.apply_prepared, self.model, steps=steps, chain_chunk=chunk
        )
        return lambda params, rows, keys: body(self.prepare(params), rows, keys)

    def local_energy(self, *, evaluation_batch=128, chain_chunk=4):
        net = self
        model = self.model
        slots = model.n_up * model.n_down * (model.sites - 1)
        k = (
            jnp.asarray(model.labels, jnp.float32)
            * jnp.float32(2 * jnp.pi)
            / jnp.asarray(model.shape, jnp.float32)
        )
        dispersion = (
            -2 * jnp.float32(model.t) * (jnp.cos(k[:, 0]) + jnp.cos(k[:, 1]))
            - 4 * jnp.float32(model.tprime) * jnp.cos(k[:, 0]) * jnp.cos(k[:, 1])
            - jnp.float32(model.mu)
        )
        kinetic = jnp.tile(dispersion, 2)
        interaction = jnp.float32(model.U / model.sites)
        modes = jnp.arange(2 * model.sites)

        def move(row, pair):
            i, j, k, l = pair
            parity = jnp.int32(0)
            for index, value in [(i, 0), (j, 0), (l, 1), (k, 1)]:
                parity += jnp.sum(jnp.where(modes < index, row, 0), dtype=jnp.int32)
                row = row.at[index].set(value)
            return 1 - 2 * (parity % 2), row

        def block(prepared, rows):
            caches = jax.vmap(lambda row: net.row_cache(prepared, row))(rows)
            source = jax.vmap(
                lambda row, cache: net.apply_prepared(prepared, row, cache)
            )(rows, caches)
            pairs, valid = jax.vmap(lambda row: legal_pair_descriptors(row, model))(
                rows
            )
            counts = valid.sum(1, dtype=jnp.int32)
            count = counts.sum()
            capacity = (
                math.ceil(len(rows) * slots / evaluation_batch) * evaluation_batch
            )
            indices = jnp.nonzero(valid.reshape(-1), size=capacity, fill_value=0)[0]
            pairs = pairs.reshape(-1, 4)
            offsets = jnp.arange(evaluation_batch)

            def body(state):
                start, total = state
                selected = jax.lax.dynamic_slice(indices, (start,), (evaluation_batch,))
                owner = selected // slots
                pair = pairs[selected]
                good = start + offsets < count
                sign, candidates = jax.vmap(move)(rows[owner], pair)
                candidates = jnp.where(good[:, None], candidates, rows[owner])
                safe = jnp.where(good[:, None], pair, pair[:, :1])
                wave = jax.vmap(
                    lambda row, cache, pair: net.apply_move(prepared, row, cache, pair)
                )(candidates, caches[owner], safe)
                diff = jnp.where(good, wave["logdet"] - source["logdet"][owner], 0.0)
                values = jnp.where(
                    good,
                    sign
                    * wave["sign"]
                    * jnp.conj(source["sign"][owner])
                    * jnp.exp(diff),
                    0j,
                )
                return start + evaluation_batch, total.at[owner].add(values)

            off = jax.lax.while_loop(
                lambda x: x[0] < count,
                body,
                (jnp.int32(0), jnp.zeros(len(rows), jnp.complex64)),
            )[1]
            diagonal = rows.astype(jnp.float32) @ kinetic + interaction * jnp.float32(
                model.n_up * model.n_down
            )
            return diagonal + interaction * off, counts

        def energy(params, rows, aux=None):
            prepared = net.prepare(params)
            width = min(chain_chunk, len(rows))
            padding = (-len(rows)) % width
            padded = jnp.concatenate([rows, jnp.repeat(rows[:1], padding, axis=0)])
            values, counts = jax.lax.map(
                lambda data: block(prepared, data),
                padded.reshape(-1, width, rows.shape[-1]),
            )
            counts = counts.reshape(-1)[: len(rows)]
            return values.reshape(-1)[: len(rows)], dict(
                legal_connections=counts.sum(),
                max_connections=counts.max(),
                fallback_groups=jnp.int32(0),
                apply=counts.mean(),
            )

        return energy


class GlobalNTB(VMCNetwork):
    """The B1 baseline shared by the two transfer models."""

    def __init__(self, model, architecture):
        self.model, self.architecture = model, dict(architecture)
        self.kernel = GlobalKernel32(model, architecture)

    def initialize(self, key):
        return original.initialize(
            key,
            model=self.model,
            architecture=self.architecture,
            tables=self.kernel.tables,
        )

    def prepare(self, p):
        return self.kernel.prepare(p)

    def score_apply(self, p, row):
        return original.apply(
            p,
            row,
            model=self.model,
            tables=self.kernel.tables,
            architecture=self.architecture,
        )

    def row_cache(self, prepared, row):
        return self.kernel.row_cache(prepared, row)

    def apply_prepared(self, prepared, row, cache=None):
        return self.kernel.apply_prepared(prepared, row, cache)

    def apply_move(self, prepared, row, cache, pair):
        return self.kernel.apply_move(prepared, row, cache, pair)
