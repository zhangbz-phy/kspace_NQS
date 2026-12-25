"""Uniform legal two-empty/two-occupied flips, arXiv:2509.09275v3 Eq. (33), with fixed spin counts.

Canonical unordered source/target spin-orbital pairs avoid descriptor duplicates.
Include up/up, down/down and up/down channels. Their union is exactly the set
of paper flips compatible with Hubbard N_up,N_down and the chosen momentum.
"""

from functools import lru_cache, partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from .hubbard import total_momentum


def make_rejection_draw(model, target, *, max_attempts=200000):
    """Uniform draw over the total-momentum sector when enumeration is infeasible.

    Independent uniform up/down subsets are drawn and kept only when the summed
    momentum equals ``target``; the conditional law is uniform over the sector,
    and the number of momenta bounds the expected number of attempts (<= n).
    """
    shape = tuple(int(item) for item in model.shape)
    sites = int(np.prod(shape))
    labels = jnp.asarray(np.asarray(model.labels, dtype=np.int32).reshape(sites, 2))
    goal = jnp.asarray(tuple(int(x) for x in target), dtype=labels.dtype)
    modulo = jnp.asarray(shape, dtype=labels.dtype)
    n_up, n_down = int(model.n_up), int(model.n_down)
    zeros = jnp.zeros(sites, dtype=jnp.int8)

    def draw(key):
        def attempt(key):
            key_up, key_down, key = jax.random.split(key, 3)
            up = jax.random.permutation(key_up, sites)[:n_up]
            down = jax.random.permutation(key_down, sites)[:n_down]
            momentum = (labels[up].sum(0) + labels[down].sum(0)) % modulo
            ok = jnp.all(momentum == goal)
            row = jnp.concatenate((zeros.at[up].set(1), zeros.at[down].set(1)))
            return key, ok, row

        def condition(state):
            return jnp.logical_and(jnp.logical_not(state[1]), state[3] < max_attempts)

        def body(state):
            key, ok, row, trial = state
            key, ok, row = attempt(key)
            return key, ok, row, trial + 1

        key, ok, row, _ = jax.lax.while_loop(
            condition,
            body,
            (key, jnp.array(False), jnp.zeros(2 * sites, dtype=jnp.int8), jnp.array(0)),
        )
        return row

    return draw


def assert_sector(data, model, target):
    values = np.asarray(data)
    if (
        not np.all((values == 0) | (values == 1))
        or not np.all(values[:, : model.sites].sum(1) == model.n_up)
        or not np.all(values[:, model.sites :].sum(1) == model.n_down)
        or not np.all(np.asarray(total_momentum(data, model)) == target)
    ):
        raise ValueError("Configuration escaped the requested particle/momentum sector")


@lru_cache(maxsize=16)
def target_tables(shape, n_up, n_down):
    n = int(np.prod(shape))
    labels = np.tile(np.array(list(np.ndindex(*shape))), (2, 1))
    groups = {}
    for i, j in combinations(range(2 * n), 2):
        key = (*((labels[i] + labels[j]) % shape), int(i >= n) + int(j >= n))
        groups.setdefault(key, []).append((i, j))
    length = max(map(len, groups.values()))
    targets = np.zeros((2 * n, 2 * n, length, 2), dtype=np.int32)
    valid = np.zeros((2 * n, 2 * n, length), dtype=bool)
    for i, j in combinations(range(2 * n), 2):
        key = (*((labels[i] + labels[j]) % shape), int(i >= n) + int(j >= n))
        entries = groups[key]
        targets[i, j, : len(entries)] = entries
        valid[i, j, : len(entries)] = True
    source_slots = np.array(list(combinations(range(n_up + n_down), 2)), dtype=np.int32)
    return targets, valid, source_slots


def legal_descriptors(row, model):
    targets, mask, source_slots = map(
        jnp.asarray, target_tables(tuple(model.shape), model.n_up, model.n_down)
    )
    occupied = jnp.nonzero(row, size=model.n_up + model.n_down)[0]
    source = occupied[source_slots]
    destinations = targets[source[:, 0], source[:, 1]]
    valid = (
        mask[source[:, 0], source[:, 1]]
        & (row[destinations[..., 0]] == 0)
        & (row[destinations[..., 1]] == 0)
    )
    sources = jnp.broadcast_to(source[:, None, :], destinations.shape)
    descriptors = jnp.concatenate((sources, destinations), axis=-1).reshape(-1, 4)
    return descriptors, valid.reshape(-1)


def propose(row, key, model):
    descriptors, valid = legal_descriptors(row, model)
    cumulative = jnp.cumsum(valid, dtype=jnp.int32)
    degree = cumulative[-1]
    rank = jax.random.randint(key, (), 0, jnp.maximum(degree, 1))
    selected = jnp.minimum(
        jnp.searchsorted(cumulative, rank, side="right"), len(descriptors) - 1
    )
    i, j, k, l = descriptors[selected]
    candidate = row.at[i].set(0).at[j].set(0).at[k].set(1).at[l].set(1)
    candidate = jnp.where(degree > 0, candidate, row)
    reverse_degree = jnp.sum(legal_descriptors(candidate, model)[1], dtype=jnp.int32)
    return candidate, dict(
        valid=(degree > 0) & (reverse_degree > 0),
        degree=degree,
        reverse_degree=reverse_degree,
        log_hastings=jnp.log(jnp.maximum(degree, 1).astype(jnp.float32))
        - jnp.log(jnp.maximum(reverse_degree, 1).astype(jnp.float32)),
    )


def make_paper_pair_sampler(network, model, *, steps, proposal_provider=propose):
    """Perform ``steps`` MH attempts, including rejections, on each chain."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("Require a positive integer number of MH steps")
    propose = partial(proposal_provider, model=model)

    def one(params, data, key):
        cache = network(params, data, None)

        def update(_, state):
            current, cache, key, accepted, invalid, degree_sum = state
            key, move_key, accept_key = jax.random.split(key, 3)
            candidate, details = propose(current, move_key)
            proposed = network(params, candidate, None)
            log_ratio = (
                2 * (proposed["logdet"] - cache["logdet"]) + details["log_hastings"]
            )
            good = (
                details["valid"]
                & (proposed["sign"] != 0)
                & (
                    (cache["sign"] == 0)
                    | (jnp.log(jax.random.uniform(accept_key)) < log_ratio)
                )
            )
            current = jnp.where(good, candidate, current)
            cache = jax.tree_util.tree_map(
                lambda a, b: jnp.where(good, a, b), proposed, cache
            )
            return (
                current,
                cache,
                key,
                accepted + good.astype(jnp.int32),
                invalid + (~details["valid"]).astype(jnp.int32),
                degree_sum + details["degree"],
            )

        data, cache, key, accepted, invalid, degree_sum = jax.lax.fori_loop(
            0,
            steps,
            update,
            (data, cache, key, jnp.int32(0), jnp.int32(0), jnp.int32(0)),
        )
        counts = jnp.zeros(8, dtype=jnp.int32).at[6].set(steps).at[7].set(accepted)
        cache = dict(
            cache,
            _legal_pair_sampling=dict(
                pair_scatterings_per_proposal=jnp.array(1.0),
                invalid_pair_proposal_fraction=invalid / steps,
                mh_tests_per_call=jnp.asarray(steps, dtype=jnp.float32),
                mean_legal_neighbors=degree_sum / steps,
                accepted_pair_scatterings_per_call=accepted.astype(jnp.float32),
            ),
        )
        return data, dict(
            cache=cache,
            key=key,
            pmove=accepted / steps,
            proposal_counts=counts,
            invalid_pair_proposals=invalid,
        )

    return jax.vmap(one, in_axes=(None, 0, 0))


def make_sampler(network, model, *, steps, chain_chunk=None):
    sampler = make_paper_pair_sampler(
        network, model, steps=steps, proposal_provider=propose
    )
    if chain_chunk is None:
        return sampler
    if (
        isinstance(chain_chunk, bool)
        or not isinstance(chain_chunk, int)
        or chain_chunk < 1
    ):
        raise ValueError("Sampling chunk must be a positive integer")

    def chunked(params, data, keys):
        size = min(len(data), chain_chunk)
        padding = (-len(data)) % size
        padded = jnp.concatenate((data, jnp.repeat(data[:1], padding, axis=0)))
        padded_keys = jnp.concatenate((keys, jnp.repeat(keys[:1], padding, axis=0)))
        final, aux = jax.lax.map(
            lambda values: sampler(params, *values),
            (
                padded.reshape(-1, size, data.shape[-1]),
                padded_keys.reshape(-1, size, keys.shape[-1]),
            ),
        )
        final = final.reshape(-1, data.shape[-1])[: len(data)]
        aux = jax.tree_util.tree_map(
            lambda value: value.reshape((-1,) + value.shape[2:])[: len(data)], aux
        )
        return final, aux

    return chunked
