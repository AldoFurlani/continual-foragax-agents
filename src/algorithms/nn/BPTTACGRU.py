# GRU counterpart of BPTTACMLP, for E154.
#
# BPTTActorCriticMLP with each RTU replaced by a GRU: same dense stack, same
# skip connection, same heads, trained the same way (T-BPTT: the GRU is
# unrolled over the seq_len axis and the gradient stops at the first step of
# each sequence). An RTU layer is a bank of independent decaying rotations
# driven by its input; it cannot make what it writes depend on what it already
# holds. A GRU can (its gates read the state), which is what following a prize
# through a run of swaps asks of a memory (src/environments/ShellGame.py).
#
# The GRU cells are named actor_gru / critic_gru (the cell owns the parameters,
# not the nn.RNN that unrolls it); freeze_rtu = "all" in rtu_ppo.py
# leaves every one of their parameters at its initial value.
#
# Shape contract, as BPTTACMLP: obs arrays carry leading axes
# (seq_len, seq_batch, ...) and `hidden` holds the recurrent state at each
# sequence's first step, one (seq_batch, d_hidden) array per branch.
import distrax
import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

from algorithms.nn.activations import get_activation


class BPTTActorCriticGRU(nn.Module):
    action_dim: int
    d_hidden: int = 128
    hidden_size: int = 64
    activation: str = "tanh"
    cont: bool = False
    use_sinusoidal_encoding: bool = False
    use_reward_trace: bool = False
    use_layernorm: bool = False

    def _sow_act(self, x, name, activation):
        """Apply the layer activation and sow the plasticity probe at the site
        that matches the nonlinearity:
          - tanh: sow PRE-activation (saturation is a pre-tanh notion; the
            saturation metric re-applies tanh to this), then activate.
          - relu: activate first, then sow POST-activation (Sokar dormancy is
            measured on the actual unit outputs).
        Returns the activated tensor. As in BPTTActorCriticMLP."""
        if self.activation == "relu":
            x = activation(x)
            self.sow("intermediates", name, x)
        else:
            self.sow("intermediates", name, x)
            x = activation(x)
        return x

    @nn.compact
    def __call__(self, hidden, obs):
        """
        hidden: ((seq_batch, d_hidden),  # actor
                 (seq_batch, d_hidden))  # critic
        obs: ((seq_len, seq_batch, obs_dim), (seq_len, seq_batch, action_dim), ...)

        Returns (final_hidden, pi, value) where pi/value carry leading
        (seq_len, seq_batch) axes.
        """
        activation = get_activation(self.activation)

        (actor_hidden, critic_hidden) = hidden

        (obs, last_action_encoded, last_reward, sine, cosine, reward_trace) = obs

        # The dense stacks are per-timestep and order-independent, so fold time
        # into the batch axis and run them once over seq_len*seq_batch rows.
        # Only the GRU needs to see the time axis.
        T, B = obs.shape[0], obs.shape[1]

        def fold(x):
            return x.reshape((T * B,) + x.shape[2:])

        def unfold(x):
            return x.reshape((T, B) + x.shape[1:])

        obs = fold(obs)
        last_action_encoded = fold(last_action_encoded)
        last_reward = fold(last_reward)
        sine = fold(sine)
        cosine = fold(cosine)
        reward_trace = fold(reward_trace)

        last_reward_plus = last_reward
        if self.use_sinusoidal_encoding:
            last_reward_plus = jnp.concatenate(
                (last_reward_plus, sine, cosine), axis=-1
            )
        if self.use_reward_trace:
            last_reward_plus = jnp.concatenate(
                (last_reward_plus, reward_trace), axis=-1
            )

        obs = jnp.reshape(obs, (obs.shape[0], -1))

        actor_embedding = nn.Dense(
            self.hidden_size,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_dense1",
        )(obs)
        if self.use_layernorm:
            actor_embedding = nn.LayerNorm(name="actor_layernorm1")(actor_embedding)
        # Plasticity-metric probe (pre-tanh for tanh, post-ReLU for relu).
        # No-op unless apply() is called with mutable=['intermediates'].
        actor_embedding = self._sow_act(actor_embedding, "actor_pre1", activation)
        actor_embedding = jnp.concatenate(
            (actor_embedding, last_action_encoded, last_reward_plus), axis=-1
        )
        actor_embedding_skip = actor_embedding

        critic_embedding = nn.Dense(
            self.hidden_size,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="critic_dense1",
        )(obs)
        if self.use_layernorm:
            critic_embedding = nn.LayerNorm(name="critic_layernorm1")(critic_embedding)
        critic_embedding = self._sow_act(critic_embedding, "critic_pre1", activation)
        critic_embedding = jnp.concatenate(
            (critic_embedding, last_action_encoded, last_reward_plus), axis=-1
        )
        critic_embedding_skip = critic_embedding

        # Recurrence: restore the time axis, unroll, then fold it away again.
        # The carry entering the unroll is a plain array, so the gradient path
        # through it terminates here -- this boundary is the T in T-BPTT.
        actor_hidden, actor_embedding = nn.RNN(
            nn.GRUCell(self.d_hidden, name="actor_gru"),
            time_major=True,
            return_carry=True,
            name="actor_unroll",
        )(unfold(actor_embedding), initial_carry=actor_hidden)
        critic_hidden, critic_embedding = nn.RNN(
            nn.GRUCell(self.d_hidden, name="critic_gru"),
            time_major=True,
            return_carry=True,
            name="critic_unroll",
        )(unfold(critic_embedding), initial_carry=critic_hidden)
        actor_embedding = fold(actor_embedding)
        critic_embedding = fold(critic_embedding)

        self.sow("intermediates", "actor_rtu_out", actor_embedding)
        self.sow("intermediates", "critic_rtu_out", critic_embedding)
        actor_embedding = jnp.concatenate((actor_embedding, actor_embedding_skip), axis=-1)
        critic_embedding = jnp.concatenate((critic_embedding, critic_embedding_skip), axis=-1)

        actor_mean = nn.Dense(self.hidden_size, kernel_init=orthogonal(2), bias_init=constant(0.0), name="actor_dense2")(actor_embedding)
        if self.use_layernorm:
            actor_mean = nn.LayerNorm(epsilon=1e-05, name="actor_layernorm2")(actor_mean)
        actor_mean = self._sow_act(actor_mean, "actor_pre2", activation)
        actor_mean = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_mean",
        )(actor_mean)
        # actor_mean: (seq_len, seq_batch, action_dim)
        actor_mean = unfold(actor_mean)
        if self.cont:
            actor_logtstd = self.param(
                "log_std", nn.initializers.zeros, (self.action_dim,)
            )
            pi = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logtstd))
        else:
            pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.hidden_size,
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="critic_dense2",
        )(critic_embedding)
        if self.use_layernorm:
            critic = nn.LayerNorm(name="critic_layernorm2")(critic)
        critic = self._sow_act(critic, "critic_pre2", activation)
        critic = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="critic_value"
        )(critic)
        # critic: (seq_len, seq_batch)
        critic = unfold(jnp.squeeze(critic, axis=-1))
        hidden = (actor_hidden, critic_hidden)
        return hidden, pi, critic

    @staticmethod
    def initialize_memory(batch_size, d_hidden, d_input=None):
        """One state per branch (actor, critic). `d_input` is accepted and
        ignored, as in BPTTActorCriticMLP."""
        del d_input
        return (
            jnp.zeros((batch_size, d_hidden)),
            jnp.zeros((batch_size, d_hidden)),
        )
