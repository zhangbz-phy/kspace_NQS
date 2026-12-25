"""Global C4v-equivariant Transformer with complex orbital heads."""

import jax
import jax.numpy as jnp
import numpy as np

from .linear import init_linear_layer, linear_layer

ELEMENTS = ("E", "R90", "R180", "R270", "Mx", "My", "Mdiag", "Manti")

#: Character table of C4v in the element order of :data:`ELEMENTS`.
CHARACTERS = {
    "A1": dict(E=1, R90=1, R180=1, R270=1, Mx=1, My=1, Mdiag=1, Manti=1),
    "A2": dict(E=1, R90=1, R180=1, R270=1, Mx=-1, My=-1, Mdiag=-1, Manti=-1),
    "B1": dict(E=1, R90=-1, R180=1, R270=-1, Mx=1, My=1, Mdiag=-1, Manti=-1),
    "B2": dict(E=1, R90=-1, R180=1, R270=-1, Mx=-1, My=-1, Mdiag=1, Manti=1),
    "E": dict(E=2, R90=0, R180=-2, R270=0, Mx=0, My=0, Mdiag=0, Manti=0),
}

#: Dimension of every irrep (the projector carries ``d_G/|G|``).
DIMENSIONS = {"A1": 1, "A2": 1, "B1": 1, "B2": 1, "E": 2}

IRREPS = tuple(CHARACTERS)

#: Elements on which the projected scalar obeys a *scalar* character relation.
#: For the two-dimensional ``E`` only ``E`` and ``C2`` act as multiples of the
#: identity; the rest rotate inside the doublet.
SCALAR_ELEMENTS = {
    name: tuple(element for element in ELEMENTS if CHARACTERS[name][element] != 0)
    for name in IRREPS
}


def validate_irrep(irrep):
    """Return ``irrep`` unchanged, or raise for an unknown label."""
    if not isinstance(irrep, str) or irrep not in CHARACTERS:
        raise ValueError(
            "Unknown C4v irrep %r; choose one of %s" % (irrep, ", ".join(IRREPS))
        )
    return irrep


def character(irrep, element):
    """Character ``chi_G(g)`` of one group element."""
    validate_irrep(irrep)
    if element not in ELEMENTS:
        raise ValueError("Unknown C4v element %r" % (element,))
    return CHARACTERS[irrep][element]


def projection_weights(irrep, elements=ELEMENTS):
    """``d_G*chi_G(g)/|G|`` for every element, in the requested order."""
    validate_irrep(irrep)
    table = CHARACTERS[irrep]
    size = len(elements)
    return {name: DIMENSIONS[irrep] * table[name] / size for name in elements}


def weights_array(irrep, elements=ELEMENTS):
    """The same weights as a plain list, convenient for jnp.asarray."""
    weights = projection_weights(irrep, elements)
    return [weights[name] for name in elements]


def element_maps(length):
    """Site permutations (x, y) -> R(x, y) with k = row*length + col."""
    xy = [(x, y) for x in range(length) for y in range(length)]

    def apply(element, x, y):
        if element == "E":
            return x, y
        if element == "R90":
            return -y, x
        if element == "R180":
            return -x, -y
        if element == "R270":
            return y, -x
        if element == "Mx":
            return x, -y
        if element == "My":
            return -x, y
        if element == "Mdiag":
            return y, x
        if element == "Manti":
            return -y, -x
        raise ValueError("Unknown C4v element %r" % (element,))

    return {
        name: tuple(
            (apply(name, x, y)[0] % length) * length + (apply(name, x, y)[1] % length)
            for x, y in xy
        )
        for name in ELEMENTS
    }


SCHEMES = ("orbit_table", "analytic_invariant")


def momentum_orbits(shape):
    """C4v orbit index of every momentum label and the number of orbits."""
    shape = tuple(int(item) for item in shape)
    length = shape[0] * shape[1]
    maps = element_maps(shape[0])
    labels = [tuple(int(item) for item in index) for index in np.ndindex(*shape)]
    orbit = -np.ones(length, dtype=np.int32)
    count = 0
    for index, label in enumerate(labels):
        if orbit[index] >= 0:
            continue
        members = set()
        for name in ELEMENTS:
            rotated = maps[name][index]
            members.add(rotated)
        for member in members:
            if orbit[member] >= 0 and orbit[member] != count:
                raise ValueError("Momentum orbit is not a single group orbit")
            orbit[member] = count
        count += 1
    if np.any(orbit < 0):
        raise ValueError("Incomplete momentum orbit table")
    return orbit, count


def invariant_features(shape, orbit):
    """``(u, v)`` of one representative of every orbit, in orbit order."""
    shape = tuple(int(item) for item in shape)
    labels = np.array(list(np.ndindex(*shape)), dtype=np.float64)
    angle = 2 * np.pi * labels / np.asarray(shape, dtype=np.float64)
    u = np.cos(angle[:, 0]) + np.cos(angle[:, 1])
    v = np.cos(angle[:, 0]) * np.cos(angle[:, 1])
    count = int(orbit.max()) + 1
    values = np.zeros((count, 2), dtype=np.float64)
    for block in range(count):
        members = np.nonzero(orbit == block)[0]
        if (
            np.max(np.abs(u[members] - u[members[0]])) > 1e-12
            or np.max(np.abs(v[members] - v[members[0]])) > 1e-12
        ):
            raise ValueError("u, v are not constant on momentum orbit %d" % block)
        values[block] = (u[members[0]], v[members[0]])
    return values


def token_tables(model, scheme="orbit_table", irrep="A1"):
    """Static integer/constant tables for a model; part of the jit closure."""
    if scheme not in SCHEMES:
        raise ValueError("Unknown position encoding scheme %r" % (scheme,))
    irrep = validate_irrep(irrep)
    shape = tuple(int(item) for item in model.shape)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(
            "The equivariant trunk requires a two-dimensional square lattice"
        )
    sites = model.sites
    orbit, orbits = momentum_orbits(shape)
    maps = element_maps(shape[0])
    permutations = np.stack(
        [
            np.concatenate((np.asarray(maps[name]), sites + np.asarray(maps[name])))
            for name in ELEMENTS
        ]
    ).astype(np.int32)
    labels = np.array(list(np.ndindex(*shape)), dtype=np.int64)
    difference = (labels[:, None, :] - labels[None, :, :]) % np.asarray(shape)
    pair_orbit = orbit[
        (difference[..., 0] * shape[1] + difference[..., 1]).reshape(-1)
    ].reshape(sites, sites)
    table = dict(
        scheme=scheme,
        sites=sites,
        orbits=orbits,
        irrep=irrep,
        irrep_weight=jnp.asarray(weights_array(irrep, ELEMENTS), dtype=jnp.float32),
        tokens=2 * sites,
        particles=model.n_up + model.n_down,
        spin=jnp.asarray(
            np.concatenate((np.zeros(sites, np.int32), np.ones(sites, np.int32)))
        ),
        orbit_token=jnp.asarray(np.concatenate((orbit, orbit))),
        pair_orbit=jnp.asarray(pair_orbit.astype(np.int32)),
        permutation=jnp.asarray(permutations),
        uv_orbit=jnp.asarray(invariant_features(shape, orbit)),
    )
    if scheme == "analytic_invariant":
        spins = np.array([[a, b] for a in (0.0, 1.0) for b in (0.0, 1.0)])
        features = np.concatenate(
            (
                np.repeat(table["uv_orbit"][None], 4, axis=0),
                np.broadcast_to(spins[:, None, :], (4, orbits, 2)),
            ),
            axis=-1,
        )
        # (orbit, sigma_i, sigma_j, 4)
        features = np.transpose(features, (1, 0, 2)).reshape(orbits, 2, 2, 4)
        table["bias_features"] = jnp.asarray(features.astype(np.float64))
    table["pair_orbit_token"] = jnp.asarray(
        np.tile(pair_orbit, (2, 2)).astype(np.int32)
    )
    return table


def norm(hidden, params, epsilon):
    mean = jnp.mean(hidden, axis=-1, keepdims=True)
    variance = jnp.mean((hidden - mean) ** 2, axis=-1, keepdims=True)
    return (hidden - mean) * jax.lax.rsqrt(variance + epsilon) * params[
        "scale"
    ] + params["bias"]


def _mlp(values, block):
    return linear_layer(
        jax.nn.gelu(linear_layer(values, **block["first"])), **block["second"]
    )


def position_embedding(params, tables, architecture):
    """Per-token position embedding: orbit lookup or an MLP of ``(u, v)``."""
    if tables["scheme"] == "orbit_table":
        per_orbit = params["position"]
    else:
        per_orbit = _mlp(tables["uv_orbit"], params["position_mlp"])
    return per_orbit[tables["orbit_token"]]


def attention_bias(params, layer, tables):
    """``(heads, token, token)`` relative bias, invariant under every element."""
    if tables["scheme"] == "orbit_table":
        table = layer["bias"]
    else:
        per_orbit = _mlp(tables["bias_features"], layer["bias_mlp"])
        table = jnp.transpose(per_orbit, (3, 1, 2, 0))
    spin_i = tables["spin"]
    spin_j = tables["spin"]
    return table[:, spin_i[:, None], spin_j[None, :], tables["pair_orbit_token"]]


def context(params, row, tables, architecture):
    tokens = tables["tokens"]
    if row.shape[-1] != tokens:
        raise ValueError("Row width does not match the token table")
    embedded = (
        params["token_embedding"][row.astype(jnp.int32)]
        + position_embedding(params, tables, architecture)
        + params["spin_embedding"][tables["spin"]]
    )
    hidden = linear_layer(embedded, **params["input_projection"])
    heads = architecture["heads"]
    epsilon = architecture["layernorm_epsilon"]
    for layer in params["layers"]:
        x = norm(hidden, layer["norm1"], epsilon)
        qkv = linear_layer(x, **layer["qkv"]).reshape(tokens, 3, heads, -1)
        q, k, v = (qkv[:, i].transpose(1, 0, 2) for i in range(3))
        logits = jnp.einsum("hnd,hmd->hnm", q, k) / jnp.sqrt(
            q.shape[-1]
        ) + attention_bias(params, layer, tables)
        weights = jax.nn.softmax(logits, axis=-1)
        attended = (
            jnp.einsum("hnm,hmd->hnd", weights, v)
            .transpose(1, 0, 2)
            .reshape(hidden.shape)
        )
        hidden = hidden + linear_layer(attended, **layer["attention_output"])
        x = norm(hidden, layer["norm2"], epsilon)
        hidden = hidden + linear_layer(
            jax.nn.gelu(linear_layer(x, **layer["ff1"])), **layer["ff2"]
        )
    return hidden


def occupied_rows(params, hidden, index, tables, architecture):
    """Complex ``(determinants, len(index), particles)`` row matrices."""
    particles = tables["particles"]
    determinants = architecture["determinants"]

    def project(head):
        table = jnp.einsum("rh,rho->ro", hidden, head["w"][index]) + head["b"][index]
        return table.reshape(len(index), determinants, particles).transpose(1, 0, 2)

    matrix = project(params["real_head"])
    if "imag_head" in params:
        matrix = matrix + 1j * project(params["imag_head"])
    return matrix


def apply(params, row, cache=None, *, model=None, tables=None, architecture=None):
    """Irrep amplitude ``sum_g w_g det A_g(n)`` with ``w_g = d_G chi_G(g)/|G|``.

    For ``A1`` every weight is ``1/8`` and the sum is the historical A1
    projection; other one-dimensional irreps flip the sign of the odd elements,
    and ``E`` keeps only the ``E`` and ``C2`` terms (``w = +1/2, -1/2``), which is
    a single component of the two-dimensional doublet.
    """
    hidden = context(params, row, tables, architecture)
    occupied = jnp.nonzero(row, size=tables["particles"])[0]
    hidden = hidden[occupied]
    indices = tables["permutation"][:, occupied]
    rows = jax.vmap(
        lambda index: occupied_rows(params, hidden, index, tables, architecture)
    )(indices)
    phases, logs = jnp.linalg.slogdet(rows)
    shift = jax.lax.stop_gradient(jnp.max(logs))
    shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
    weight = (
        tables["irrep_weight"]
        .reshape((-1,) + (1,) * (phases.ndim - 1))
        .astype(phases.dtype)
    )
    value = jnp.sum(weight * phases * jnp.exp(logs - shift))
    magnitude = jnp.abs(value)
    zero = jnp.asarray(0.0, dtype=value.dtype)
    return dict(
        sign=jnp.where(
            magnitude > 0, value / jnp.where(magnitude > 0, magnitude, 1.0), zero
        ),
        logdet=jnp.log(magnitude) + shift,
    )


def initialize(key, *, model, architecture, tables):
    embedding, hidden = architecture["embedding"], architecture["hidden"]
    tokens, particles = tables["tokens"], tables["particles"]
    determinants, heads = architecture["determinants"], architecture["heads"]
    orbits = tables["orbits"]
    keys = iter(jax.random.split(key, 16 + architecture["layers"] * 3))
    params = dict(
        token_embedding=jax.random.normal(next(keys), (2, embedding)),
        spin_embedding=jax.random.normal(next(keys), (2, embedding)),
        input_projection=init_linear_layer(next(keys), embedding, hidden),
    )
    if tables["scheme"] == "orbit_table":
        params["position"] = jax.random.normal(next(keys), (orbits, embedding))
    else:
        params["position_mlp"] = dict(
            first=init_linear_layer(next(keys), 2, architecture["position_hidden"]),
            second=init_linear_layer(
                next(keys), architecture["position_hidden"], embedding
            ),
        )

    def layer_norm():
        return dict(scale=jnp.ones(hidden), bias=jnp.zeros(hidden))

    layers = []
    for _ in range(architecture["layers"]):
        layer = dict(
            norm1=layer_norm(),
            norm2=layer_norm(),
            qkv=init_linear_layer(next(keys), hidden, 3 * hidden),
            attention_output=init_linear_layer(next(keys), hidden, hidden),
            ff1=init_linear_layer(next(keys), hidden, architecture["feedforward"]),
            ff2=init_linear_layer(next(keys), architecture["feedforward"], hidden),
        )
        if tables["scheme"] == "orbit_table":
            # Neutral at step zero; the relative bias is a free per-orbit table.
            layer["bias"] = jnp.zeros((heads, 2, 2, orbits))
        else:
            layer["bias_mlp"] = dict(
                first=init_linear_layer(next(keys), 4, architecture["bias_hidden"]),
                second=init_linear_layer(
                    next(keys), architecture["bias_hidden"], heads, use_zeros=True
                ),
            )
        layers.append(layer)
    params["layers"] = layers
    output = particles * determinants

    def head(k):
        return jax.vmap(lambda q: init_linear_layer(q, hidden, output))(
            jax.random.split(k, tokens)
        )

    params["real_head"] = head(next(keys))
    params["imag_head"] = head(next(keys))
    return params
