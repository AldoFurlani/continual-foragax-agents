from dataclasses import replace
from functools import partial
from typing import Any, Dict, Tuple, cast

import haiku as hk
import jax
import jax.numpy as jnp
import optax
from ml_instrumentation.Collector import Collector

import utils.chex as cxu
from algorithms.nn.DRQN import DRQN, AgentState, DeltaQMetrics, Hypers, q_loss
from algorithms.nn.NNAgent import Metrics as BaseMetrics

# DRQN trained by Fixed Point Propagation ("Training Recurrent Neural Networks
# Online by Learning Explicit State Variables", ICLR 2020 submission).
#
# DRQN already replays T-step windows from the recurrent state stored while
# acting, which is the paper's "FPP without state updating". FPP makes two of
# those stored states learnable variables, per sampled window:
#
#   s_start  the state entering the window's first step,
#   s_end    the state entering the step after the window's last trained step.
#
# The unroll from s_start produces s_hat, its prediction of s_end, and the
# per-window loss is
#
#   mean_t TD(t)  +  lambda / 2 * || s_end - s_hat ||^2 .
#
# The weights take their usual optimizer step on the batch mean of that loss.
# Both states take a plain SGD step of size `fpp_state_lr` on their own
# window's loss and are written back to the replay buffer, so later samples of
# those slots start from the corrected states.
#
# Departures from the paper, which only covers supervised prediction:
#   - the task loss is the TD error at every step of the window, not a
#     prediction loss at its last step;
#   - the target network unrolls from the stored states and never updates them;
#   - there is no burn-in: it would overwrite the state FPP is learning.


@cxu.dataclass
class FPPHypers(Hypers):
    fpp_lambda: float
    fpp_state_lr: float


# fpp_gap: mean || s_end - s_hat || over the batch, before the update.
# fpp_state_change: mean L1 change applied to a stored state by the update.
@cxu.dataclass
class FPPMetrics(BaseMetrics):
    fpp_gap: jax.Array
    fpp_state_change: jax.Array


@cxu.dataclass
class FPPDeltaQMetrics(DeltaQMetrics):
    fpp_gap: jax.Array
    fpp_state_change: jax.Array


# The state steps of the last update, waiting to be written to the buffer:
# window b adds d_start[b] at time slot t_start[b] and d_end[b] at t_end[b].
# All zero when there is nothing to write.
@cxu.dataclass
class FPPAgentState(AgentState):
    fpp_t_start: jax.Array
    fpp_t_end: jax.Array
    fpp_d_start: jax.Array
    fpp_d_end: jax.Array


class FPP_DRQN(DRQN):
    def __init__(
        self,
        observations: Tuple,
        actions: int,
        params: Dict,
        collector: Collector,
        seed: int,
    ):
        super().__init__(observations, actions, params, collector, seed)

        if self.burn_in_steps > 0:
            raise ValueError(
                "FPP_DRQN learns the state entering each window, so it cannot be "
                f"combined with burn-in (burn_in_steps={self.burn_in_steps})."
            )
        if isinstance(self.state.buffer_state.experience["carry"], tuple):
            raise ValueError(
                "FPP_DRQN needs a recurrent state that is a single array (GRU or "
                "BPTT RTU cores); this representation carries a tuple."
            )

        hypers = FPPHypers(
            **self.state.hypers.__dict__,
            fpp_lambda=params.get("fpp_lambda", 1.0),
            fpp_state_lr=params.get("fpp_state_lr", 0.1),
        )
        metrics_cls = FPPDeltaQMetrics if self.delta_q_metric else FPPMetrics
        metrics = metrics_cls(
            **self.state.metrics.__dict__,
            fpp_gap=jnp.float32(0.0),
            fpp_state_change=jnp.float32(0.0),
        )
        state_size = self.state.buffer_state.experience["carry"].shape[-1]
        self.state = FPPAgentState(
            **{
                k: v
                for k, v in self.state.__dict__.items()
                if k != "hypers" and k != "metrics"
            },
            hypers=hypers,
            metrics=metrics,
            fpp_t_start=jnp.zeros(self.batch_size, dtype=jnp.int32),
            fpp_t_end=jnp.zeros(self.batch_size, dtype=jnp.int32),
            fpp_d_start=jnp.zeros((self.batch_size, state_size)),
            fpp_d_end=jnp.zeros((self.batch_size, state_size)),
        )

    # Where the state steps reach the buffer matters for cost. The update runs
    # inside a `lax.cond` (a select over the whole buffer under vmap), and a
    # scatter into the buffer after the update's sample forces a copy of the
    # stored states on every update: at a 1M buffer that was ~46 ms per step
    # against ~6 ms. So the update only records its steps, and they are
    # written at the start of the next environment step, before that step's
    # transition is added. No sample falls in between, so the next update
    # still sees them. With nothing pending this adds zeros.
    def _apply_pending_states(self, state: Any) -> Any:
        buffer_state = self._write_back_states(
            state.buffer_state,
            state.fpp_t_start,
            state.fpp_t_end,
            state.fpp_d_start,
            state.fpp_d_end,
        )
        return replace(
            state,
            buffer_state=buffer_state,
            fpp_d_start=jnp.zeros_like(state.fpp_d_start),
            fpp_d_end=jnp.zeros_like(state.fpp_d_end),
        )

    @partial(jax.jit, static_argnums=(0, 5))
    def _step_impl(self, state, reward, obs, extra, update: bool):
        state = self._apply_pending_states(state)
        return super()._step_impl(state, reward, obs, extra, update)

    @partial(jax.jit, static_argnums=(0, 4))
    def _end_impl(self, state, reward, extra, update: bool):
        state = self._apply_pending_states(state)
        return super()._end_impl(state, reward, extra, update)

    @partial(jax.jit, static_argnums=0)
    def _update(self, state: AgentState):
        updates = state.updates + 1

        state.key, buffer_sample_key = jax.random.split(state.key)
        batch = self.buffer.sample(state.buffer_state, buffer_sample_key)

        state, metrics, d_start, d_end = self._computeUpdate(
            state, batch.experience, batch.probabilities
        )
        # The buffer is built with add_batch_size=1 and period=1, so a sampled
        # item index is the time slot of the window's first step in row 0, and
        # the window wraps around the circular time axis.
        max_length = state.buffer_state.experience["carry"].shape[1]
        window = self.n_step + self.sequence_length
        t_start = (batch.indices % max_length).astype(jnp.int32)
        t_end = ((t_start + window - 1) % max_length).astype(jnp.int32)

        target_params = jax.lax.cond(
            updates % state.hypers.target_refresh == 0,
            lambda: state.params,
            lambda: state.target_params,
        )

        return replace(
            state,
            updates=updates,
            target_params=target_params,
            fpp_t_start=t_start,
            fpp_t_end=t_end,
            fpp_d_start=d_start,
            fpp_d_end=d_end,
        ), metrics

    def _write_back_states(self, buffer_state, t_start, t_end, d_start, d_end):
        stored = buffer_state.experience["carry"]
        # Additive, so a slot hit more than once in a batch (sampled twice, or
        # the end of one window and the start of another) gets every step.
        stored = stored.at[0, t_start].add(d_start).at[0, t_end].add(d_end)
        experience = {**buffer_state.experience, "carry": stored}
        return replace(buffer_state, experience=experience)

    @partial(jax.jit, static_argnums=0)
    def _computeUpdate(self, state: AgentState, batch: Dict, weights: jax.Array):
        hypers = cast(FPPHypers, state.hypers)
        s_start = batch["carry"][:, 0]
        s_end = batch["carry"][:, -1]

        grad_fn = jax.grad(self._fpp_loss, argnums=(0, 1, 2), has_aux=True)
        (grad, g_start, g_end), metrics = grad_fn(
            state.params,
            s_start,
            s_end,
            state.target_params,
            batch,
            hypers.fpp_lambda,
        )
        optimizer = self._build_optimizer(state.hypers.optimizer, state.hypers.swr)

        updates, new_optim = optimizer.update(grad, state.optim, state.params)
        new_params = optax.apply_updates(state.params, updates)
        metrics["weight_change"] = jax.tree.reduce(
            lambda total, leaf: total + jnp.sum(jnp.abs(leaf)),
            updates,
            initializer=jnp.array(0.0, dtype=jnp.float32),
        )

        # The loss is a batch mean and each state appears only in its own
        # window, so scaling by the batch size recovers the gradient of that
        # window's loss.
        batch_size = s_start.shape[0]
        d_start = -hypers.fpp_state_lr * batch_size * g_start
        d_end = -hypers.fpp_state_lr * batch_size * g_end
        metrics["fpp_state_change"] = 0.5 * (
            jnp.mean(jnp.sum(jnp.abs(d_start), axis=-1))
            + jnp.mean(jnp.sum(jnp.abs(d_end), axis=-1))
        )

        return (
            replace(state, params=new_params, optim=new_optim),
            metrics,
            d_start,
            d_end,
        )

    # Of shape: <batch, sequence, *feat>
    def _fpp_loss(
        self,
        params: hk.Params,
        s_start: jax.Array,
        s_end: jax.Array,
        target: hk.Params,
        batch: Dict,
        fpp_lambda: Any,
    ):
        x = batch["x"][:, :-1]
        xp = batch["x"][:, 1:]
        a = batch["a"][:, :-1]
        r = batch["r"][:, :-1]
        g = batch["gamma"][:, :-1]
        reset = batch["reset"][:, :-1]
        reset_p = batch["reset"][:, 1:]
        scalars = batch["scalars"][:, :-1]
        scalars_p = batch["scalars"][:, 1:]

        # carry[t] is the state entering step t, as stored while acting.
        stored_carry = self._slice_carry(batch["carry"], 0, -1)
        carry = self._set_carry_start(stored_carry, s_start)
        carryp = jax.lax.stop_gradient(self._slice_carry(batch["carry"], 1, None))

        phi, states, _ = self.phi(
            params, x, scalars=scalars, carry=carry, reset=reset, is_target=False
        )
        phi_p = self.phi(
            target, xp, scalars=scalars_p, carry=carryp, reset=reset_p, is_target=True
        )[0]

        qs = self.q(params, phi)
        qsp = self.q(target, phi_p)

        delta_q = {}
        if self.delta_q_metric:
            delta_q = self._delta_q(params, x, scalars, reset, stored_carry, qs)

        B, T = qs.shape[:2]
        losses, batch_metrics = jax.vmap(q_loss, in_axes=0)(
            qs.reshape(B * T, -1),
            a.ravel(),
            r.ravel(),
            g.ravel(),
            qsp.reshape(B * T, -1),
        )
        td_loss = losses.reshape(B, T).mean(axis=1)

        # states[:, -1] is the state after the last trained step: the unroll's
        # prediction of s_end. If the step s_end enters starts a new episode,
        # the two belong to different episodes and there is nothing to match.
        s_hat = states[:, -1]
        same_episode = ~batch["reset"][:, -1]
        sq_gap = jnp.sum(jnp.square(s_end - s_hat), axis=-1) * same_episode
        penalty = 0.5 * fpp_lambda * sq_gap

        loss = jnp.mean(td_loss + penalty)

        metrics = {
            "loss": loss,
            "abs_td_error": jnp.mean(jnp.abs(batch_metrics["delta"])),
            "squared_td_error": jnp.mean(jnp.square(batch_metrics["delta"])),
            "fpp_gap": jnp.mean(jnp.sqrt(sq_gap)),
            **delta_q,
        }

        return loss, metrics
