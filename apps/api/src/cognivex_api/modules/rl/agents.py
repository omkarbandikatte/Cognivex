"""Learning agents for the inventory MDP. Each returns a deterministic policy (an order quantity
per stock level) so all methods can be scored EXACTLY by policy evaluation, with no Monte-Carlo
noise in the comparison."""

import numpy as np
import torch
from torch import nn

from cognivex_api.modules.rl.env import IntArray, InventoryEnv
from cognivex_ml.rl import gae, td_control


def _features(env: InventoryEnv, s: torch.Tensor) -> torch.Tensor:
    """Scaled stock level plus a one-hot code. The one-hot lets a small net represent sharp
    per-state decisions (the (s, S) policy is a step function); the scalar helps generalise."""
    return torch.cat(
        [s.float().unsqueeze(1) / env.capacity, nn.functional.one_hot(s, env.n_states).float()], 1
    )


def q_learning(
    env: InventoryEnv, rng: np.random.Generator, episodes: int = 3000, horizon: int = 60
) -> IntArray:
    Q = td_control(
        env.step,
        env.n_states,
        env.n_actions,
        lambda r: int(r.integers(env.n_states)),
        episodes,
        rng,
        env.gamma,
        alpha=0.05,
        epsilon=0.2,
        max_steps=horizon,
    )
    return Q.argmax(axis=1).astype(np.int64)


def dqn(
    env: InventoryEnv, seed: int, steps: int = 30_000, batch: int = 128, target_every: int = 500
) -> IntArray:
    """Deep Q-network (Mnih et al., 2015): Q(s, .) from a neural net, trained on TD targets.
    Two stabilisers: an experience REPLAY buffer (breaks correlation between consecutive
    samples) and a frozen TARGET network (the regression target doesn't chase itself)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_in = env.n_states + 1
    net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, env.n_actions))
    target = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, env.n_actions))
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    S = np.zeros(steps, dtype=np.int64)
    A, R, S2 = np.zeros(steps, dtype=np.int64), np.zeros(steps), np.zeros(steps, dtype=np.int64)
    s = int(rng.integers(env.n_states))
    for t in range(steps):
        eps = max(0.05, 1.0 - t / (0.5 * steps))  # linear decay: explore early, exploit late
        if rng.random() < eps:
            a = int(rng.integers(env.n_actions))
        else:
            with torch.no_grad():
                a = int(net(_features(env, torch.tensor([s]))).argmax())
        s2, r, _ = env.step(s, a, rng)
        S[t], A[t], R[t], S2[t] = s, a, r / 10.0, s2  # reward scaling keeps targets O(1)
        s = (
            s2 if rng.random() > 0.02 else int(rng.integers(env.n_states))
        )  # occasional reset: coverage
        if t >= batch:
            idx = torch.from_numpy(rng.integers(0, t + 1, batch))
            sb, ab, rb, s2b = (torch.from_numpy(x)[idx] for x in (S, A, R, S2))
            with torch.no_grad():
                y = rb.float() + env.gamma * target(_features(env, s2b)).max(1).values
            q = net(_features(env, sb)).gather(1, ab.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y)  # Huber: robust to large TD errors
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        if t % target_every == 0:
            target.load_state_dict(net.state_dict())
    with torch.no_grad():
        policy: IntArray = (
            net(_features(env, torch.arange(env.n_states))).argmax(1).numpy().astype(np.int64)
        )
    return policy


class ActorCritic(nn.Module):
    def __init__(self, d_in: int, n_actions: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 64), nn.Tanh())
        self.pi = nn.Linear(64, n_actions)
        self.v = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def ppo(
    env: InventoryEnv,
    seed: int,
    iterations: int = 150,
    n_envs: int = 16,
    rollout: int = 64,
    epochs: int = 4,
    clip: float = 0.2,
    lam: float = 0.95,
    entropy: float = 0.01,
) -> IntArray:
    """Proximal Policy Optimisation (Schulman et al., 2017), actor-critic with GAE.

    Per iteration: collect n_envs x rollout steps with the current policy, compute GAE
    advantages, then take several minibatch epochs on the clipped surrogate
    L = -min(r A, clip(r) A) + c_v (V - G)^2 - c_e H(pi). Clipping allows sample reuse
    without the policy collapsing; the entropy bonus delays premature determinism."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic(env.n_states + 1, env.n_actions)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    states = rng.integers(0, env.n_states, n_envs)
    for _ in range(iterations):
        obs, acts, logps, rews, vals = [], [], [], [], []
        for _ in range(rollout):
            with torch.no_grad():
                logits, v = model(_features(env, torch.from_numpy(states)))
                logp_all = torch.log_softmax(logits, 1)
                a = torch.multinomial(logp_all.exp(), 1).squeeze(1)
            out = [env.step(int(s), int(x), rng) for s, x in zip(states, a.numpy(), strict=True)]
            obs.append(states.copy())
            acts.append(a)
            logps.append(logp_all.gather(1, a.unsqueeze(1)).squeeze(1))
            vals.append(v)
            rews.append([r / 10.0 for _, r, _ in out])
            states = np.array([s2 for s2, _, _ in out])
        with torch.no_grad():
            last_v = model(_features(env, torch.from_numpy(states)))[1].numpy()
        V = torch.stack(vals).numpy()  # (rollout, n_envs)
        Rw = np.array(rews)
        adv = np.stack(
            [gae(Rw[:, e], V[:, e], float(last_v[e]), env.gamma, lam) for e in range(n_envs)], 1
        )
        ret = torch.from_numpy(adv + V).float().flatten()
        advt = torch.from_numpy(adv).float().flatten()
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)  # normalised advantages: scale-free steps
        ob = torch.from_numpy(np.stack(obs)).flatten()
        ac, old = torch.stack(acts).flatten(), torch.stack(logps).flatten()
        for _ in range(epochs):
            perm = torch.randperm(len(ob))
            for start in range(0, len(ob), 256):
                mb = perm[start : start + 256]
                logits, v = model(_features(env, ob[mb]))
                logp_all = torch.log_softmax(logits, 1)
                ratio = torch.exp(logp_all.gather(1, ac[mb].unsqueeze(1)).squeeze(1) - old[mb])
                ent = -(logp_all.exp() * logp_all).sum(1)
                surr = torch.min(
                    ratio * advt[mb], torch.clamp(ratio, 1 - clip, 1 + clip) * advt[mb]
                )
                loss = -surr.mean() + 0.5 * ((v - ret[mb]) ** 2).mean() - entropy * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
    with torch.no_grad():
        policy: IntArray = (
            model(_features(env, torch.arange(env.n_states)))[0].argmax(1).numpy().astype(np.int64)
        )
    return policy
