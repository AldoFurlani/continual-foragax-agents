# pyright: reportAttributeAccessIssue=false, reportArgumentType=false
"""freeze_rtu in rtu_ppo.py: which parameters the optimizer leaves alone."""
import jax
import jax.numpy as jnp
import optax
import pytest
from flax.traverse_util import flatten_dict

from algorithms.nn.BPTTACMLP import BPTTActorCriticMLP
from algorithms.nn.RealTimeACMLP import RealTimeActorCriticMLP
from rtu_ppo import _param_labels

D_HIDDEN, HIDDEN_SIZE, ACTION_DIM = 8, 6, 4


def params_of(cls):
    net = cls(action_dim=ACTION_DIM, d_hidden=D_HIDDEN, hidden_size=HIDDEN_SIZE)
    lead = (1, 1) if cls is BPTTActorCriticMLP else (1,)
    obs = tuple(
        jnp.zeros((*lead, *shape))
        for shape in [(5, 5, 3), (ACTION_DIM,), (1,), (1,), (1,), (1,)]
    )
    hidden = cls.initialize_memory(1, D_HIDDEN, HIDDEN_SIZE + ACTION_DIM + 1)
    return net.init(jax.random.PRNGKey(0), hidden, obs)


@pytest.mark.parametrize("cls", [RealTimeActorCriticMLP, BPTTActorCriticMLP])
def test_labels(cls):
    params = params_of(cls)
    plain = flatten_dict(_param_labels(params), sep="/")
    assert set(plain.values()) == {"pi", "vf"}
    # "all": r, theta and the two input weight matrices, actor and critic.
    # "recurrence": r and theta only.
    for mode, ends in [
        ("all", ("r_param", "theta_param", "wx1/kernel", "wx2/kernel")),
        ("recurrence", ("r_param", "theta_param")),
    ]:
        frozen = flatten_dict(_param_labels(params, freeze_rtu=mode), sep="/")
        rtu = {path for path, label in frozen.items() if label == "frozen"}
        assert len(rtu) == 2 * len(ends)
        for end in ends:
            assert sum(path.endswith(end) for path in rtu) == 2
        assert all("_rtu/" in path for path in rtu)
        # Everything else keeps its optimizer
        assert all(frozen[path] == plain[path] for path in plain if path not in rtu)


@pytest.mark.parametrize("mode", ["all", "recurrence"])
@pytest.mark.parametrize("cls", [RealTimeActorCriticMLP, BPTTActorCriticMLP])
def test_frozen_parameters_do_not_move(cls, mode):
    params = params_of(cls)
    labels = _param_labels(params, freeze_rtu=mode)
    tx = optax.partition(
        {"pi": optax.adam(1e-2), "vf": optax.adam(1e-2), "frozen": optax.set_to_zero()},
        labels,
    )
    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    updates, _ = tx.update(grads, tx.init(params), params)
    new = flatten_dict(optax.apply_updates(params, updates), sep="/")
    old = flatten_dict(params, sep="/")
    for path, label in flatten_dict(labels, sep="/").items():
        moved = bool((new[path] != old[path]).any())
        assert moved == (label != "frozen"), path


def test_labels_conv():
    """The conv agents of E148 name their RTUs the same way."""
    from algorithms.nn.BPTTACConv import BPTTActorCriticConv

    net = BPTTActorCriticConv(action_dim=ACTION_DIM, d_hidden=D_HIDDEN, hidden_size=HIDDEN_SIZE)
    obs = tuple(
        jnp.zeros((1, 1, *shape))
        for shape in [(5, 5, 3), (ACTION_DIM,), (1,), (1,), (1,), (1,)]
    )
    params = net.init(
        jax.random.PRNGKey(0), BPTTActorCriticConv.initialize_memory(1, D_HIDDEN), obs
    )
    for mode, ends in [
        ("all", ("r_param", "theta_param", "wx1/kernel", "wx2/kernel")),
        ("recurrence", ("r_param", "theta_param")),
    ]:
        frozen = flatten_dict(_param_labels(params, freeze_rtu=mode), sep="/")
        rtu = {path for path, label in frozen.items() if label == "frozen"}
        assert len(rtu) == 2 * len(ends)
        for end in ends:
            assert sum(path.endswith(end) for path in rtu) == 2
