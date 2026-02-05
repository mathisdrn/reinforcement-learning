# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     notebook_metadata_filter: jupytext,kernelspec
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: reinforcement-learning (3.13.5)
#     language: python
#     name: python3
# ---

# %% [markdown]
# You own a bike store. During week $t$, the (random) demand is $D_t$ units.
# On Monday morning you may choose to command $A_t$ additional units: they are delivered immediately before the shop opens. For each week:
#
#   * Maintenance cost: $h$ per unit in stock left from the previous week (no maintenance is needed for newly commanded items)
#   * Command cost: $c$ for each unit ordered + $c_0$ per command
#   * Sales profit: $p$ per unit sold
#   * Constraint:
#     - your warehouse has a maximal capacity of $M$ unit (any additionnal bike gets stolen)
#     - you cannot sell bikes that you don't have in stock
#
#
# * State: number of bikes in stock left from the last week => state space $\mathcal{S} = \{0,\dots, M\}$
# * Action: number of bikes commanded at the beginning of the week => action space $\mathcal{A} = \{0, \dots ,M\}$
# * Reward = balance of the week: if you command $a_t$ bikes,
# $$r_t = -c_0 \mathbb{1}_{(a_t >0)}- c \times a_t - h\times s_t + p \times \min(D_t, s_t+a_t, M)$$
# * Transitions: you end the week with the number of bikes $$s_{t+1} = \max\big(0, \min(M, s_t + a_t)  - D_t \big)$$
#
# Our goal is to minimize the discounted sum of rewards, starting from an initial stock $s_1$, that is to find a policy whose value is
# $$V^*(s_1) = \max_{\pi}\mathbb{E}_{\pi}\left[\sum_{s=1}^{\infty} \gamma^{s-1}r_s\right].$$

# %%
import random as rd

import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt

# %% [markdown]
# ### Problem parameters

# %%
M = 15  # stock capacity
h = 0.3  # maintenance cost (per unit)
c = 0.5  # ordering cost (per unit)
c0 = 0.3  # fix delivery cost per command
p = 1  # selling price (per unit)

# %% [markdown]
# ### Specifying the demand distribution
#
# We choose a (truncated) geometric distribution, for which
# $$\mathbb{P}(D_t = m) = q(1-q)^m \ \ \forall m \in \{0,\dots,M-1\}$$
# and $\mathbb{P}(D_t = M) = 1 - \sum_{m=0}^{M-1}\mathbb{P}(D_t = m)$.

# %%
# demand distribution (truncated geometric with parameter q)
q = 0.1
pdem = np.array([q * (1 - q) ** m for m in range(M + 1)])
pdem[M] = pdem[M] + 1 - np.sum(pdem)

print("the average demand is ", np.sum([m * pdem[m] for m in range(M + 1)]))


def SimuDemand(pdem):
    cpdem = np.cumsum(pdem)
    i = 0
    u = rd.random()
    while u > cpdem[i]:
        i = i + 1
    return i


print("a simulated demand is ", SimuDemand(pdem))

# %% [markdown]
# ### Encoding of the MDP


# %%
def nextstate(s, a, d, M):
    # computes the next state if the demand is d
    return max(0, min(M, s + a) - d)


def nextreward(s, a, d, M, c, c0, h, p):
    # computes the reward if the demand is d
    rew = -c * a - h * s + p * min(M, d, s + a)
    if a > 0:
        rew = rew - c0
    return rew


class StoreManagement(gym.Env):
    """Retail Store Management environment
    The environment defines which actions can be taken at which point and
    when the agent receives which reward.
    """

    def __init__(self, FirstState):

        # General variables defining the environment
        self.Stock_Capacity = M
        self.Maintenance_Cost = h
        self.Order_Cost = c
        self.Delivery_Cost = c0
        self.Selling_Price = p
        self.Demand_Distribution = pdem

        # Define the action space
        self.action_space = gym.spaces.Discrete(self.Stock_Capacity + 1)

        # Define the state space (state space = observation space in this example)
        self.observation_space = gym.spaces.Discrete(self.Stock_Capacity + 1)

        # current time step
        self.curr_step = -1

        # initial state
        self.state = FirstState

    def step(self, action):
        """Simulates a transition following an action in the current state
        action : int
        """
        self.curr_step += 1
        # simulate the demand
        Demand = SimuDemand(self.Demand_Distribution)
        # compute the reward
        reward = nextreward(
            self.state,
            action,
            Demand,
            self.Stock_Capacity,
            self.Order_Cost,
            self.Delivery_Cost,
            self.Maintenance_Cost,
            self.Selling_Price,
        )
        # compute the next state
        self.state = nextstate(self.state, action, Demand, self.Stock_Capacity)
        # return 4 elements: observation / reward / termination? (no terminal state here) / information (optional)
        return self.state, reward, False, {}

    def reset(self, InitialStock):
        """Reset the state of the environment and returns an initial observation."""
        self.curr_step = -1
        self.state = InitialStock

    def _render(self, mode="human"):
        """Optional visualization of the interaction: none here"""
        return


# %% [markdown]
# ### A function that simulates a trajectory under a policy Pi starting from some state $s_0$


# %%
def SimulateTrajectory(T, Pi, s0):
    """Return a vector of T successive states and a vector of T successive rewards"""
    Rewards = np.zeros(T + 1)
    States = np.zeros(T + 1)
    env = StoreManagement(s0)
    for t in range(T):
        States[t] = env.state
        action = Pi(env.state)
        state, rew, x, y = env.step(action)
        Rewards[t] = rew
    return States, Rewards


# %% [markdown]
# ### Running simulations with three simple baselines

# %%
s1 = 10  # initial stock
gamma = 0.97  # discount factor


def PiUniform(s):
    # pick uniformly at random in {0,1,...,M-s}
    x = rd.sample(range(M + 1 - s), 1)
    return s + x[0]


def PiConstant(s, c=3):
    # oder a constant number of c bikes
    return min(c, M - s)


def PiThreshold(s, m1=4, m2=10):
    # if less than m1 bikes in stock, refill it up to m2
    action = 0
    if s <= m1:
        action = m2 - s
    return action


T = int(
    np.log(1 / (0.001 * (1 - gamma))) / np.log(1 / gamma)
)  # truncation of the infinite sum
States1, Rewards1 = SimulateTrajectory(T, PiUniform, s1)
States2, Rewards2 = SimulateTrajectory(T, PiConstant, s1)
States3, Rewards3 = SimulateTrajectory(T, PiThreshold, s1)

# plot cumulative discounted reward (on a single run):
plt.figure()
plt.plot(
    np.cumsum(Rewards1 * np.array([gamma**t for t in range(T + 1)])),
    label="random policy",
)
plt.plot(
    np.cumsum(Rewards2 * np.array([gamma**t for t in range(T + 1)])),
    label="constant policy",
)
plt.plot(
    np.cumsum(Rewards3 * np.array([gamma**t for t in range(T + 1)])),
    label="threshold policy",
)
plt.xlabel("weeks")
plt.ylabel("cumulated discounted reward")
plt.legend()


# %% [markdown]
# ### Evolution of the stock

# %%
plt.figure()
plt.plot(States3[range(100)])
plt.xlabel("weeks")
plt.ylabel("stock")
plt.title("Evolution of the stock under a threshold policy")

# %%
