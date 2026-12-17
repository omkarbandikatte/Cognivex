# Phase 12: Reinforcement learning

**What was built**

* `cognivex_ml.rl` (NumPy):
  * **bandits:** ε-greedy, UCB1, Thompson sampling, plus a regret simulator
  * **tabular MDPs:** value iteration, exact policy evaluation, policy iteration
  * **TD control:** Q-learning and SARSA
  * **policy-gradient maths:** discounted returns, **GAE**, the **PPO clipped objective**
* `apps/api/modules/rl`:
  * a **warehouse inventory MDP**, solved exactly with dynamic programming and compared
    against tabular Q-learning, **DQN** and **PPO** (PyTorch)
  * persistent per-tenant **Thompson-sampling A/B experiments**

---

## 1. The RL problem

An agent observes a **state** s, takes an **action** a, gets a **reward** r and moves to a
new state s′. The goal is a **policy** π(a|s) that maximises the expected discounted return:

\[ G_t = \sum_{k\ge0} \gamma^k r_{t+k}, \qquad 0 \le \gamma < 1 \]

How RL differs from supervised learning:

* There are no labels, only rewards that may be **delayed**.
* Actions change **which data you see**.
* You must **explore** to learn and **exploit** to earn.

**Use it when** decisions are sequential and have consequences (inventory, pricing, robotics,
recommendations, LLM preference tuning). **Avoid it when** a supervised model or a known
optimisation solves the problem: RL is sample-hungry and hard to debug.

## 2. Bandits: RL with one state

K arms with unknown success rates. Regret = Σ (μ\* − μ_chosen).

| Algorithm | Idea | Regret |
|---|---|---|
| ε-greedy | Explore at random with probability ε | Linear (constant ε never stops exploring) |
| UCB1 | Pick argmax mean + √(2 ln t / n): optimism | O(Σ ln T / gap) |
| Thompson | Sample from each Beta posterior, play the best sample | O(ln T), excellent in practice |

**Measured regret** (T = 5000, mean of 10 runs):

| True rates | Random | ε-greedy | UCB1 | Thompson |
|---|---|---|---|---|
| 0.04 / 0.06 / 0.15 | 333 | 50 | 118 | **18** |
| 0.05 / 0.10 / 0.12 / 0.08 | 163 | 52 | 110 | **35** |

**Lesson: UCB1 lost to ε-greedy here.** Its bonus √(2 ln t / n) is calibrated for rewards
anywhere in [0, 1], but conversion rates near 0.1 have variance p(1−p) ≈ 0.09. The bonus is far
too wide, so UCB1 over-explores. Variance-aware versions (UCB-V, KL-UCB) fix this. Thompson
adapts automatically because the Beta posterior *is* the uncertainty.

**Production experiments** (`/v1/rl/experiments`):

1. `create` an experiment with up to 10 arms.
2. `assign` returns an arm via Thompson sampling from the stored counts.
3. `reward` reports 0 or 1 for that arm.
4. The **summary** gives posterior mean, 95% credible interval and **P(best)**, from 20k
   Monte-Carlo draws.

* **The whole bandit state is two integers per arm**, so requests are stateless and any replica
  can serve them.
* **Rewards use an atomic SQL increment** (`UPDATE … SET successes = successes + 1`). Python
  read-modify-write would lose updates under concurrency.
* **Tested:** 400 simulated visitors; traffic shifted to the 15% arm, P(best) > 0.9, and all
  400 updates were counted.

**Bandit vs A/B test:** a fixed A/B split measures cleanly but wastes traffic on losers.
Bandits earn while learning, but give biased effect estimates. Bandits suit short-lived
decisions (headlines, promotions); A/B tests suit decisions you need to measure precisely.

## 3. MDPs and dynamic programming

**Bellman optimality:**

\[ V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s'|s,a)\, V^*(s') \Big] \]

The Bellman operator is a **γ-contraction** in the max-norm:
‖TV − TU‖∞ ≤ γ ‖V − U‖∞. So **value iteration** converges to the unique fixed point from any
start, and the error shrinks by γ every sweep.

* **Policy evaluation** (exact): solve (I − γP_π)V = R_π, which costs O(S³).
* **Policy iteration:** alternate evaluate and improve. It is monotone by the policy improvement
  theorem, and finite because there are finitely many policies. Ties keep the current action,
  or the loop can cycle.

**Measured on the inventory MDP** (21 states × 21 actions):

| Method | Iterations | Time |
|---|---|---|
| Value iteration | 409 sweeps | 5 ms |
| Policy iteration | 6 iterations | — |

Both produce the same policy (asserted in the service). With γ = 0.95, about 409 sweeps is what
γ^k < 10⁻⁸ × scale predicts.

## 4. The inventory problem (`env.py`)

Each day:

1. Observe stock s (0–20).
2. Order a units (0–20).
3. Poisson(4) demand arrives; unmet demand is lost.

**Reward:** 8 × sold − 3 × ordered − 10 × [ordered > 0] − 0.5 × leftover − 4 × unmet.

The **fixed order cost** punishes ordering a little every day, and **holding cost** punishes a
full shelf. Theory (Scarf, 1960) says the optimum is an **(s, S) policy**: when stock drops
below s, order up to S. DP found it exactly: **s = 4, S = 13**, so stock 0 orders 13, stock 3
orders 10, and stock 4 or more orders nothing. A test verifies the structure.

Because the model is known, **every learned policy is scored exactly** by policy evaluation
against the true optimum, with no Monte-Carlo noise. Scores are % of optimal mean value over
all starting stock levels:

| Policy | Seed 0 | Seed 1 | Worst-state gap | Train time |
|---|---|---|---|---|
| Optimal (value iteration) | 100% | 100% | 0 | 5 ms |
| Best (s, S) by grid search | 100% | 100% | 0 | — |
| Naive "order 4 every day" | 36.2% | 36.2% | 202 | — |
| Tabular Q-learning (3000 episodes) | 97.5% | 95.8% | 16–20 | 0.8 s |
| DQN (30k steps) | 99.0% | 99.3% | 3 | ~12 s |
| PPO (150 iterations) | **99.8%** | **99.6%** | ~1 | ~3.3 s |

**Reading it:**

* With a known model, **DP wins outright**: exact, in milliseconds. Model-free RL earns its keep
  only when the dynamics are unknown or too big to tabulate. It's still the right teaching
  setup, because the optimum gives ground truth.
* **Q-learning** leaves errors in rarely visited states (high stock levels it seldom reaches).
  Function approximation (DQN, PPO) shares information across neighbouring states.
* **DQN** needed a replay buffer, a target network, reward scaling (÷10), a Huber loss and
  ε-decay. Without them, TD targets chase themselves and diverge (the "deadly triad":
  bootstrapping + function approximation + off-policy data).
* **PPO** was the most accurate and stable here. Normalised GAE advantages, clipping and
  gradient-norm clipping all matter.

## 5. Model-free control

**Q-learning (off-policy):**

\[ Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big] \]

It learns the greedy policy's values while behaving ε-greedily.

**SARSA (on-policy):** uses the action actually taken next, Q(s′, a′), so it learns the value
of the exploring policy itself. It is safer near "cliffs" and slightly less greedy. Both learn
the optimal corridor policy (tested). Q-learning's estimates approach V\* within 0.1.

**DQN** replaces the table with a network. It minimises the Huber loss between Q(s, a) and
r + γ max Q_target(s′, ·), using samples from a replay buffer.

## 6. Policy gradients and PPO

**Policy gradient theorem:**

\[ \nabla J(\theta) = \mathbb{E}\big[\sum_t \nabla \log \pi_\theta(a_t|s_t)\, A_t\big] \]

* **REINFORCE** uses A = G_t, which is unbiased but very noisy. Subtracting a **baseline**
  V(s) keeps it unbiased and reduces variance.
* **GAE:** A_t = Σ (γλ)^k δ_{t+k}, where δ_t = r_t + γV(s_{t+1}) − V(s_t).
  * λ = 0 gives the TD advantage (low variance, biased).
  * λ = 1 gives return − V (unbiased, noisy).
  * Tests check both limits and the episode-end cut.
* **PPO clip:** L = min(rA, clip(r, 1 ± ε)A), where r = π_new / π_old.
  * Gains are capped once the policy has moved ε in the good direction.
  * Losses are not softened: the objective is pessimistic.
  * This lets one batch be reused for several epochs without the policy collapsing.
  * Tests check all four sign cases.

**RLHF connection (Phase 06):**

* PPO is how InstructGPT optimised a reward model while a KL penalty kept it close to the
  reference model.
* **DPO** (implemented in Phase 06) reaches the same optimum without RL, directly from
  preference pairs.

## 7. Security and safety

* **Reward misspecification:** agents maximise *the reward you wrote*, not the one you meant.
  Measured with exact DP:

  | Stockout penalty | Price | Optimal policy |
  |---|---|---|
  | 4 | 8 | Reorder below 4, up to 13 |
  | 0 | 8 | Reorder below **3**, up to 13 (slightly riskier) |
  | 0 | 4 | **Never order anything** |

  The last case means "empty shelves, customers turned away", because lost goodwill costs
  nothing in the reward. Every business cost the agent should respect must appear in the reward
  or as a constraint.
* **Safe deployment:** learned policies are shown next to the DP optimum
  (`/inventory/recommend` returns both). In production, run offline evaluation, then shadow
  mode, then a limited rollout with guardrails (an order cap here).
* **Experiments:** role-gated creation, input patterns on names, bounded arm counts and
  horizons, tenant isolation (another tenant gets 404), atomic updates.

## 8. Interview questions

1. Prove value iteration converges. What controls the rate?
2. Why can policy iteration take only 6 iterations when value iteration takes 409 sweeps?
3. Q-learning vs SARSA: which one learns the value of the greedy policy, and why?
4. What is the deadly triad? Which DQN components address each part?
5. Why does subtracting a baseline not bias the policy gradient?
6. What do λ = 0 and λ = 1 mean in GAE?
7. Walk through the PPO clip for a positive and a negative advantage.
8. Why did UCB1 lose to ε-greedy on low conversion rates? How would you fix it?
9. Design a promotion-banner bandit for 50 replicas. Where is the state? What races exist?
10. Your inventory agent stops ordering altogether. Diagnose it (hint: the reward and the margin).
