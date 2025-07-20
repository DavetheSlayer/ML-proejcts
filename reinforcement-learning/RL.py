#!/usr/bin/env python
# coding: utf-8

# # Setup
# Planner __init__ expects a reward and transition matrix P, which is a nested dictionary 
# [OpenAI Gym](https://gymnasium.farama.org/) style discrete environment where
# P[state][action] is a list of tuples (probability, next state, reward, terminal).
# 
# The gym blackjack environment does not include this matrix, so we'll use the BlackjackWrapper class to create a wrapped gym environment, which modifies the observation space and includes P.  

# In[ ]:


pip uninstall -y bettermdptools


# In[1]:


# ── uninstall the old snapshot ─────────────────────────────────
get_ipython().system('pip uninstall -y bettermdptools')

# ── install the latest master branch directly from GitHub ─────
get_ipython().system('pip install --upgrade git+https://github.com/jlm429/bettermdptools.git')


# In[5]:


import gymnasium as gym, bettermdptools as bmdp, sys
print("Gymnasium version:", gym.__version__)
print("Bettermdptools:", bmdp.__version__ if hasattr(bmdp, "__version__") else "imported")
env = gym.make("Blackjack-v1")   # should create without errors


# In[5]:


import bettermdptools as bmdp, pkgutil, inspect

# top-level names
print(sorted(name for name in dir(bmdp) if not name.startswith("_")))

# search sub-modules for something containing "blackjack"
for modinfo in pkgutil.walk_packages(bmdp.__path__, bmdp.__name__ + "."):
    if "blackjack" in modinfo.name:
        mod = __import__(modinfo.name, fromlist=["dummy"])
        print(modinfo.name, "→", [n for n in dir(mod) if not n.startswith("_")])


# In[7]:


import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner import Planner

# 1️⃣  Wrap the env
env_raw   = gym.make("Blackjack-v1")
env       = BlackjackWrapper(env_raw)      # adds .P, .R, .state_index
print("States:", len(env.P))               # should print 360


# In[7]:


import inspect, bettermdptools as bmdp
print("Planner signature:", inspect.signature(bmdp.algorithms.planner.Planner))
# should show: (P, R, discount=1.0, ...)


# In[8]:


import inspect, pkgutil
def show_public(obj, prefix=""):
    for name in dir(obj):
        if not name.startswith("_"):
            print(prefix + name)

show_public(bmdp.envs)                     # top-level submodules
show_public(__import__("bettermdptools.envs.blackjack_wrapper",
                       fromlist=["dummy"]))


# In[9]:


[k for k in dir(env) if any(x in k.lower() for x in ("model","tabular","p","r"))]


# In[10]:


import inspect
for name, member in inspect.getmembers(env, inspect.isroutine):
    if "model" in name or "tabular" in name:
        print("maybe use:", name)

print("has P:", hasattr(env, "P"), "has R:", hasattr(env, "R"))


# In[17]:


import numpy as np
P = env.P
nS, nA = len(P), len(P[0])           # 290 × 2

R = np.zeros((nS, nA))
for s in range(nS):
    for a in range(nA):
        R[s, a] = sum(prob * r for prob, _, r, _ in P[s][a])


# In[12]:


import inspect
print(inspect.signature(Planner))          # shows __init__ signature


# # Blavkjack

# ## Blackjack VI/PI

# In[81]:


# 1️⃣  attach what Planner needs
env.R     = R        # reward matrix you computed earlier
env.gamma = 1.0      # discount factor (Planner looks for this)

# 2️⃣  build the planner  –  NO extra keywords
from bettermdptools.algorithms.planner import Planner
planner = Planner(env)            # only one positional arg


# In[ ]:


# Cell 1 – imports & wrapper  (fast)
import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner import Planner

env_raw = gym.make("Blackjack-v1")
env     = BlackjackWrapper(env_raw)
planner = Planner(env.P)

# Cell 2 – VI (≈180 sweeps) & PI (≈3 loops)
V_vi, vi_curve, pi_vi   = planner.value_iteration(theta=1e-4, n_iters=200)
V_pi, pi_changes, pi_pi = planner.policy_iteration(theta=1e-4, n_iters=10)

# Cell 3 – evaluation
def eval_policy(policy, episodes=10_000):
    wins=draws=losses=0
    to_state = env.transform_obs
    for _ in range(episodes):
        obs,_ = env_raw.reset(); done=False
        while not done:
            obs, r, term, trunc, _ = env_raw.step(int(policy[to_state(obs)]))
            done = term or trunc
        if r>0: wins+=1
        elif r==0: draws+=1
        else: losses+=1
    tot=wins+draws+losses
    return wins/tot, draws/tot, losses/tot

win, draw, lose = eval_policy(pi_vi)
print(f"VI/PI win–draw–lose: ({win:.3f}, {draw:.3f}, {lose:.3f})")
print("VI sweeps:", len(vi_curve), " PI loops:", len(pi_changes))


# In[18]:


# 1️⃣  Imports and wrapper
import gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner import Planner

env_raw = gym.make("Blackjack-v1")
env     = BlackjackWrapper(env_raw)
planner = Planner(env.P)                # one-arg signature

# 2️⃣  Value Iteration  (recreates V_vi, vi_curve, pi_vi)
V_vi, vi_curve, pi_vi = planner.value_iteration(
        gamma = 1.0,
        theta = 1e-4,
        n_iters = 200        # cap (name from signature)
)

# 3️⃣  Evaluation helper (define once per kernel)
def eval_policy(policy, episodes=10_000):
    wins = draws = losses = 0
    to_state = env.transform_obs
    for _ in range(episodes):
        obs,_ = env_raw.reset(); done=False
        while not done:
            s = to_state(obs)
            obs, r, term, trunc, _ = env_raw.step(int(policy[s]))
            done = term or trunc
        if r>0: wins+=1
        elif r==0: draws+=1
        else: losses+=1
    tot = wins+draws+losses
    return wins/tot, draws/tot, losses/tot

# 4️⃣  Evaluate
win, draw, lose = eval_policy(pi_vi, episodes=10_000)
print(f"VI win–draw–lose: ({win:.3f}, {draw:.3f}, {lose:.3f})")


# In[15]:


import inspect
print(inspect.signature(planner.value_iteration))


# In[20]:


import inspect
print(inspect.signature(planner.policy_iteration))
# → (gamma=1.0, n_iters=50, theta=1e-10, dtype=<class 'numpy.float32'>)


# In[ ]:


# Blackjack – VI & PI  

import time, numpy as np, matplotlib.pyplot as plt, seaborn as sns, gymnasium as gym
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.planner     import Planner
sns.set_style("white")

# ─── Env & maps ──────────────────────────────────────────────────────────
env_raw = gym.make("Blackjack-v1")
env     = BlackjackWrapper(env_raw)
to_sid  = env.transform_obs
P       = env.P                          # transition structure
nS      = len(P);   nA = len(P[0])

# reverse map id → (player, dealer, ace)
id2obs = np.empty((nS,3), int)
for p in range(4,22):
    for d in range(1,11):
        for ace in (0,1):
            sid = to_sid((p,d,ace))
            if sid is not None:
                id2obs[sid] = (p,d,ace)

# helpers
def compute_Q(V, gamma):
    """Return Q[s,a] from state-values V using env.P."""
    Q = np.zeros((nS, nA))
    for s in range(nS):
        for a in range(nA):
            for p, s2, r, done in P[s][a]:
                Q[s,a] += p * (r + gamma * V[s2] * (not done))
    return Q

def policy_eval(pi, gamma, theta=1e-4, max_iter=1000):
    V = np.zeros(nS)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(nS):
            v = V[s]
            a = pi[s]
            V[s] = sum(p * (r + gamma * V[s2] * (not d))
                       for p,s2,r,d in P[s][a])
            delta = max(delta, abs(v-V[s]))
        if delta < theta: break
    return V

def rollout(pi, episodes=10_000, seed=0):
    rng  = np.random.default_rng(seed)
    w=d=l=0
    for _ in range(episodes):
        obs,_ = env_raw.reset(seed=int(rng.integers(1e9)))
        done=False
        while not done:
            sid  = to_sid(obs);  a = int(pi[sid])
            obs,r,term,trunc,_ = env_raw.step(a); done = term or trunc
        if   r>0: w+=1
        elif r==0: d+=1
        else: l+=1
    n=episodes; return w/n,d/n,l/n

# ─── 1) Value-Iteration ─────────────────────────────────────────────────
gamma, theta = 1.0, 1e-4
V = np.zeros(nS);   delta_vi = []
t0 = time.perf_counter()
for sweep in range(500):
    Q      = compute_Q(V, gamma)
    V_new  = np.max(Q, axis=1)
    delta  = np.max(np.abs(V_new - V))
    delta_vi.append(delta);  V = V_new
    if delta < theta: break
vi_time = time.perf_counter() - t0
pi_vi   = np.argmax(compute_Q(V, gamma), axis=1)
print(f"VI  | sweeps: {sweep+1:3d}   time: {vi_time:.3f} s")

# ─── 2) Policy-Iteration ────────────────────────────────────────────────
pi = np.random.randint(0, nA, size=nS); loop_counts=[]
t0  = time.perf_counter()
for loop in range(20):
    V  = policy_eval(pi, gamma, theta)
    Q  = compute_Q(V, gamma)
    pi_new = np.argmax(Q, axis=1)
    changed = np.count_nonzero(pi_new != pi)
    loop_counts.append(changed)
    pi = pi_new
    if changed==0: break
pi_time = time.perf_counter() - t0
pi_pi   = pi.copy()
print(f"PI  | loops : {loop+1:3d}   time: {pi_time:.3f} s")

# ─── 3) Win/Draw/Lose stats ─────────────────────────────────────────────
print("\nWin–Draw–Lose (10 000 games each)")
print("VI :", np.round(rollout(pi_vi),3))
print("PI :", np.round(rollout(pi_pi),3))

# ─── 4) Convergence plots ───────────────────────────────────────────────
sns.set_style("whitegrid", {'grid.linestyle':':'})
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4))

ax1.semilogy(range(1,len(delta_vi)+1),delta_vi,'o-')
ax1.set(title="Blackjack – Value-Iteration convergence",
        xlabel="Sweep", ylabel="max |ΔV| (log)")

ax2.bar(range(1,len(loop_counts)+1), loop_counts,
        color='tab:orange', width=0.6)
ax2.set(title="Blackjack – Policy-Iteration convergence",
        xlabel="Policy-iteration loop", ylabel="# states changed")
ax2.set_xlim(0.5, len(loop_counts)+0.5)
ax2.set_ylim(0, max(loop_counts)*1.1)

fig.tight_layout(); plt.show()

# ─── 5) Policy heat-maps (hard/soft × VI/PI) ────────────────────────────
policy_vi = np.full((18,10,2),-1);  policy_pi = np.full_like(policy_vi,-1)
for sid in range(nS):
    p,d,ace = id2obs[sid]
    policy_vi[p-4,d-1,ace] = pi_vi[sid]
    policy_pi[p-4,d-1,ace] = pi_pi[sid]

titles_mats=[
  ("VI policy – Hard (no usable ace)", policy_vi[:,:,0]),
  ("VI policy – Soft (usable ace)"   , policy_vi[:,:,1]),
  ("PI policy – Hard (no usable ace)", policy_pi[:,:,0]),
  ("PI policy – Soft (usable ace)"   , policy_pi[:,:,1]),
]

fig = plt.figure(figsize=(12,7),constrained_layout=True)
gs  = fig.add_gridspec(2,3,width_ratios=[1,1,0.05])
for i,(ttl,mat) in enumerate(titles_mats):
    r,c=divmod(i,2); ax=fig.add_subplot(gs[r,c])
    im=ax.imshow(mat.T,origin='lower',vmin=0,vmax=1,cmap='coolwarm',
                 extent=[4,22,1,11],aspect='auto')
    ax.set(title=ttl,xlabel="Player sum",ylabel="Dealer up-card")
cax=fig.add_subplot(gs[:,2])
cb = fig.colorbar(im,cax=cax)
cb.set_ticks([0,1]); cb.set_ticklabels(["0 = Stick","1 = Hit"])
cb.ax.set_ylabel("Greedy action")
plt.show()


# In[40]:


import numpy as np, matplotlib.pyplot as plt

# ── 1.  Build reverse mapping  state_id → obs tuple ────────────
to_state = env.transform_obs               # wrapper helper
id2obs    = {}

for player in range(4, 22):                # 4 … 21
    for dealer in range(1, 11):            # 1 … 10
        for ace in (0, 1):
            obs = (player, dealer, ace)
            try:
                sid = to_state(obs)
            except Exception:
                continue                   # some tuples raise on call
            if sid is not None:            # skip truly unreachable
                id2obs[sid] = obs

print("Recovered", len(id2obs), "states")  # should print 290

# ── 2.  Build 18 × 10 × 2 policy tensor ───────────────────────
policy = np.full((18, 10, 2), -1, dtype=int)   # initialise with -1
for sid, obs in id2obs.items():
    p_sum, dealer, ace = obs
    policy[p_sum-4, dealer-1, ace] = pi_vi[sid]   # 0 = stick, 1 = hit

# ── 3.  Heat-map figure ───────────────────────────────────────
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
titles = ["Hard hands (no usable ace)", "Soft hands (usable ace)"]
for i in range(2):
    im = ax[i].imshow(policy[:, :, i].T, origin="lower",
                      cmap="coolwarm", vmin=0, vmax=1)
    ax[i].set_xticks(range(18));  ax[i].set_xticklabels(range(4, 22))
    ax[i].set_yticks(range(10));  ax[i].set_yticklabels(range(1, 11))
    ax[i].set_xlabel("Player sum"); ax[i].set_ylabel("Dealer up-card")
    ax[i].set_title(titles[i])
fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.8,
             label="0 = Stick   1 = Hit")
fig.set_constrained_layout(True)
fig.savefig("bj_policy_heatmap.png", dpi=300)


# In[53]:


# signed matrix  →  absolute values  →  sweep-wise max
vi_error = np.abs(vi_curve).max(axis=1)      # 1-D length = n_sweeps


# In[65]:


import numpy as np, matplotlib.pyplot as plt

V_mat  = vi_curve.astype(float)                    # ( n_sweeps+1 , n_states )
delta  = np.abs(np.diff(V_mat, axis=0)).max(axis=1)

# ---- robust cut ----------------------------------------------------------
# keep values until the error stops strictly decreasing
cut_idx = np.argmax(delta[1:] >= delta[:-1]) + 1   # first non-decrease
if cut_idx == 1:                                   # all decreasing
    cut_idx = len(delta)

vi_error = delta[:cut_idx]                         # trimmed 1-D curve
# --------------------------------------------------------------------------

plt.semilogy(vi_error, marker='o')
plt.title("Blackjack – VI convergence (γ = 1, θ = 1×10⁻⁴)")
plt.xlabel("Sweep"); plt.ylabel("max |ΔV|  (log)")
plt.tight_layout(); plt.savefig("bj_vi_convergence.png", dpi=300)
plt.show()

print(f"Converged in {len(vi_error)} sweeps")


# In[79]:


import numpy as np, matplotlib.pyplot as plt

# 1️⃣  pull distinct policies until they stop changing
Pi = [pi_changes[0]]                         # first policy
for row in pi_changes[1:]:
    if not np.array_equal(row, Pi[-1]):      # new policy?
        Pi.append(row.copy())
    else:
        break                                # policy stable → done

# 2️⃣  count state flips between successive policies
loop_counts = []
for k in range(1, len(Pi)):
    flips = (Pi[k] != Pi[k-1]) & (Pi[k] != 0)   # ignore unreachable 0s
    loop_counts.append(flips.sum())

print("PI converged in", len(loop_counts), "loops")   # should be 2 loops

# 3️⃣  bar plot
plt.figure(figsize=(5,4))
plt.bar(range(len(loop_counts)), loop_counts, width=0.6, color="steelblue")
plt.title("Blackjack – PI convergence")
plt.xlabel("Loop"); plt.ylabel("# states modified")
for i,c in enumerate(loop_counts):
    plt.text(i, c+5, str(c), ha="center")
plt.tight_layout(); plt.savefig("bj_pi_convergence.png", dpi=300)
plt.show()


# ## Blackjack SARSA

# ### Plain SARSA

# In[36]:


import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.rl import RL

# ─── Environment & Agent ───────────────────────────────────────
env_raw = gym.make("Blackjack-v1")
env     = BlackjackWrapper(env_raw)
agent   = RL(env)
to_state = env.transform_obs  # raw obs → flat state index

# ─── Hyperparameters ──────────────────────────────────────────
n_episodes          = 50_000
gamma               = 1.0    # undiscounted
init_alpha, min_alpha           = 0.5, 0.01
alpha_decay_ratio   = 0.5
init_epsilon, min_epsilon       = 1.0, 0.1
epsilon_decay_ratio = 0.9


# In[38]:


Q, V, pi, Q_track, pi_track, rewards = agent.sarsa(
    n_episodes=n_episodes,
    gamma=gamma,
    init_alpha=init_alpha,
    min_alpha=min_alpha,
    alpha_decay_ratio=alpha_decay_ratio,
    init_epsilon=init_epsilon,
    min_epsilon=min_epsilon,
    epsilon_decay_ratio=epsilon_decay_ratio
)


# In[39]:


def eval_policy(policy, episodes=10_000, seed=42):
    wins = draws = losses = 0
    for i in range(episodes):
        obs, _ = env_raw.reset(seed=seed + i)
        done = False
        while not done:
            s = to_state(obs)
            a = int(policy[s])
            obs, r, term, trunc, _ = env_raw.step(a)
            done = term or trunc
        if   r > 0: wins  += 1
        elif r == 0: draws += 1
        else:       losses+= 1
    total = wins + draws + losses
    return wins/total, draws/total, losses/total

# (a) Episode returns & (b) moving average
window = 500
ma     = np.convolve(rewards, np.ones(window)/window, mode="valid")
x_ma   = np.arange(window-1, window-1 + len(ma))

plt.figure(figsize=(8,4))
plt.plot(rewards, alpha=0.3, label="Episode return")
plt.plot(x_ma, ma,    lw=2,    label=f"{window}-episode MA")
plt.title("Blackjack SARSA Learning Curve")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.legend()
plt.tight_layout()
plt.show()

# (c) Final policy performance
win, draw, lose = eval_policy(pi, episodes=10_000)
print(f"SARSA win–draw–lose: ({win:.3f}, {draw:.3f}, {lose:.3f})")


# ### Plain SARSA & lambda

# In[34]:


# ──────────────────────────  Cell 1 : Imports & setup  ──────────────────────────
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.algorithms.rl import RL

SEED = 42
np.random.seed(SEED)

env_raw = gym.make("Blackjack-v1")
env     = BlackjackWrapper(env_raw)
agent   = RL(env)
to_state = env.transform_obs

# Hyper-params
n_episodes = 50_000
gamma = 1.0
init_alpha, min_alpha = 0.5, 0.01
alpha_decay_ratio = 0.5
init_epsilon, min_epsilon = 1.0, 0.1
epsilon_decay_ratio = 0.9
lambda_ = 0.9          # trace parameter
window = 500           # MA window for curves
track_interval = 1_000 # snapshot cadence

def downsample_snapshots(track, keep_every):
    """
    Return a list with snapshots at indices 0, keep_every, 2*keep_every, …,
    plus the final snapshot.
    """
    step = keep_every
    trimmed = [track[i] for i in range(0, len(track), step)]
    if (len(track)-1) % step:                   # ensure the very last one
        trimmed.append(track[-1])
    return trimmed

# ──────────────────────────  Cell 2 : plain SARSA  ─────────────────────────────
# plain SARSA (unchanged call)
Q_sa, V_sa, pi_sa, Qtrk_sa, pitrk_sa, rew_sa = agent.sarsa(
    n_episodes=n_episodes, gamma=gamma,
    init_alpha=init_alpha, min_alpha=min_alpha, alpha_decay_ratio=alpha_decay_ratio,
    init_epsilon=init_epsilon, min_epsilon=min_epsilon, epsilon_decay_ratio=epsilon_decay_ratio
)

# NEW: down-sample to 1 000-episode cadence
pitrk_sa_ds = downsample_snapshots(pitrk_sa, keep_every=track_interval)

# ──────────────────────────  Cell 3 : SARSA(λ) runs for two λ’s ─────────────────────────────
lambda_vals = [0.9, 0.8]
sarsa_lams  = {}

for lam in lambda_vals:
    Q_lm, V_lm, pi_lm, Qtrk_lm, pitrk_lm, rew_lm = sarsa_lambda(
        env_raw, env, to_state,
        n_episodes, gamma,
        init_alpha, min_alpha, alpha_decay_ratio,
        init_epsilon, min_epsilon, epsilon_decay_ratio,
        lambda_=lam,
        track_interval=track_interval,
        seed=SEED
    )
    sarsa_lams[lam] = {
        'pi':      pi_lm,
        'rewards': np.array(rew_lm),
        'pitrk':   pitrk_lm
    }

# ──────────────────────────  Cell 4 : evaluation ─────────────────────────────
win_sa, draw_sa, lose_sa = eval_policy(pi_sa)
print(f"SARSA(λ=0)          win–draw–lose = ({win_sa:.3f}, {draw_sa:.3f}, {lose_sa:.3f})")

for lam in lambda_vals:
    w,d,l = eval_policy(sarsa_lams[lam]['pi'])
    print(f"SARSA(λ={lam:.1f}) win–draw–lose = ({w:.3f}, {d:.3f}, {l:.3f})")

# ──────────────────────────  Cell 5 : learning curves ─────────────────────────────
ma_sa   = np.convolve(rew_sa,  np.ones(window)/window, mode='valid')
x_sa    = np.arange(window-1, window-1+len(ma_sa))

plt.figure(figsize=(8,4))
# plain SARSA
plt.plot(x_sa, ma_sa, lw=2, color='tab:blue', label='SARSA (λ=0)')
# two traces
colors = ['tab:red','tab:green']
for (lam,c) in zip(lambda_vals, colors):
    rew = sarsa_lams[lam]['rewards']
    ma  = np.convolve(rew, np.ones(window)/window, mode='valid')
    x   = np.arange(window-1, window-1+len(ma))
    plt.plot(x, ma, lw=2, color=c, linestyle='--', label=f'SARSA(λ={lam})')

plt.title("Blackjack: SARSA vs SARSA(λ)")
plt.xlabel("Episode"); plt.ylabel("Return")
plt.legend(); plt.tight_layout(); plt.show()

# ──────────────────────────  Cell 6 : convergence curves ─────────────────────────────
def frac_changes(track):
    return np.array([np.mean(track[i] != track[i-1])
                     for i in range(1, len(track))])

MIN_POS = 1e-5   # floor for plotting

# 1) plain SARSA (λ=0) – use your downsampled agent.sarsa snapshots
pitrk_00 = pitrk_sa_ds                # already at 1 000-ep cadence
fc_00    = frac_changes(pitrk_00)
fc_00c   = np.clip(fc_00, MIN_POS, None)
x_00     = np.arange(1, len(fc_00c)+1) * track_interval

# 2) SARSA(λ=0.9) – **do not** downsample again
pitrk_09 = sarsa_lams[0.9]['pitrk']   # already snapped every 1 000 ep
fc_09    = frac_changes(pitrk_09)
fc_09c   = np.clip(fc_09, MIN_POS, None)
x_09     = np.arange(1, len(fc_09c)+1) * track_interval

# 3) SARSA(λ=0.8)
pitrk_08 = sarsa_lams[0.8]['pitrk']
fc_08    = frac_changes(pitrk_08)
fc_08c   = np.clip(fc_08, MIN_POS, None)
x_08     = np.arange(1, len(fc_08c)+1) * track_interval

# (optional) sanity‐check first few raw values:
print("λ=0   first five:", fc_00[:5])
print("λ=0.9 first five:", fc_09[:5])
print("λ=0.8 first five:", fc_08[:5])

# now plot all three on a log-y axis
plt.figure(figsize=(8,4))
plt.semilogy(x_00, fc_00c, color='tab:blue',  lw=2, label='SARSA (λ=0)')
plt.semilogy(x_09, fc_09c, color='tab:red',   lw=2, ls='--', label='SARSA (λ=0.9)')
plt.semilogy(x_08, fc_08c, color='tab:green', lw=2, ls='--', label='SARSA (λ=0.8)')
plt.title("Policy Convergence (fraction actions changed)")
plt.xlabel("Episode")
plt.ylabel("Fraction changed (log scale)")
plt.legend()
plt.tight_layout()
plt.show()


# In[32]:


# ─────────────────── Cell 6 : textbook-style Blackjack heat-maps ──────────────
import numpy as np
import matplotlib.pyplot as plt

def make_policy_tensor(pi):
    """
    Returns a 18×10×2 tensor:
        dims: [player 4-21, dealer 1-10, ace∈{0,1}]
        value: 0 = stick, 1 = hit, -1 = unreachable
    """
    tensor = np.full((18, 10, 2), -1, dtype=int)
    for player in range(4, 22):
        for dealer in range(1, 11):
            for ace in (0, 1):
                try:
                    sid = env.transform_obs((player, dealer, ace))
                except Exception:
                    continue           # wrapper may reject impossible tuples
                tensor[player-4, dealer-1, ace] = pi[sid]
    return tensor

def plot_policy(pi, title_prefix):
    pol = make_policy_tensor(pi)
    titles = [f"{title_prefix}: Hard hands (no usable ace)",
              f"{title_prefix}: Soft hands (usable ace)"]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, ace in enumerate((0, 1)):
        im = ax[i].imshow(pol[:, :, ace].T, origin="lower",
                          cmap="coolwarm", vmin=0, vmax=1)
        ax[i].set_xticks(range(18)); ax[i].set_xticklabels(range(4, 22))
        ax[i].set_yticks(range(10)); ax[i].set_yticklabels(range(1, 11))
        ax[i].set_xlabel("Player sum"); ax[i].set_ylabel("Dealer up-card")
        ax[i].set_title(titles[i])
    cbar = fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.8,
                        label="0 = Stick   1 = Hit")
    fig.set_constrained_layout(True)
    plt.show()

# --- Plot SARSA and SARSA(λ) policies ----------------------------------------
plot_policy(pi_sa,  "SARSA")
plot_policy(pi_lam, f"SARSA(λ={lambda_})")


# # Cartpole

# ## Cartpole VI/PI

# In[3]:


# Modified PI (not vanilla)

import time
import numpy as np
import gymnasium as gym
import scipy.sparse as sp
from cartpole_wrapper import CartpoleWrapper

# ─── 0) GLOBAL SETTINGS ─────────────────────────────────────────
SEED         = 42
np.random.seed(SEED)

gamma        = 0.999        # discount factor
theta_vi     = 1e-4         # VI tolerance
max_vi_iter  = 500          # max VI sweeps

eval_sweeps  = 10           # Jacobi sweeps per MPI loop
mpi_loops    = 20           # max MPI loops

# ─── rollout helper ─────────────────────────────────────────────
def rollout(policy, wrapped, episodes=10):
    total = 0.0
    for _ in range(episodes):
        s, _ = wrapped.reset(seed=SEED)
        ep = 0.0
        for t in range(500):
            a, (s, r, term, trunc, _) = int(policy[int(s)]), wrapped.step(int(policy[int(s)]))
            ep += r
            if term or trunc:
                break
        total += ep
    return total / episodes

# ─── single-experiment runner ────────────────────────────────────
def run_experiment(name, cfg, threshold_bins, angle_params=None):
    if angle_params:
        cfg.update(angle_params)
    cfg['threshold_bins'] = threshold_bins
    print(f"\n>>> Experiment: {name}\n    bins: {{pos={cfg['position_bins']}, vel={cfg['velocity_bins']}, ang_vel={cfg['angular_velocity_bins']}}}\n    angle_params: {angle_params}")
    # build and wrap env
    env    = gym.make("CartPole-v1")
    wrapped= CartpoleWrapper(env, **cfg)
    P      = wrapped.P
    nS     = len(P)
    # build sparse matrices
    rows0, cols0, data0 = [], [], []
    rows1, cols1, data1 = [], [], []
    R0 = np.zeros(nS)
    R1 = np.zeros(nS)
    done = np.zeros(nS, dtype=bool)
    for s in range(nS):
        for p,s2,r,d in P[s][0]: rows0.append(s); cols0.append(s2); data0.append(p); R0[s]+=p*r; done[s] |= d
        for p,s2,r,d in P[s][1]: rows1.append(s); cols1.append(s2); data1.append(p); R1[s]+=p*r; done[s] |= d
    P0 = sp.csr_matrix((data0,(rows0,cols0)), shape=(nS,nS))
    P1 = sp.csr_matrix((data1,(rows1,cols1)), shape=(nS,nS))
    mask = (~done).astype(float)
    # Value Iteration
    V = np.zeros(nS)
    t0 = time.time()
    for sweep in range(1, max_vi_iter+1):
        Q0 = R0 + gamma * (P0.dot(V) * mask)
        Q1 = R1 + gamma * (P1.dot(V) * mask)
        V_new = np.maximum(Q0,Q1)
        if np.max(np.abs(V_new - V)) < theta_vi:
            break
        V = V_new
    vi_time = time.time() - t0
    policy_vi = (Q1 > Q0).astype(int)
    # Modified Policy Iteration
    policy_pi = policy_vi.copy()
    V_pi      = np.zeros(nS)
    t0 = time.time()
    loops=0
    for loop in range(1, mpi_loops+1):
        for _ in range(eval_sweeps):
            R_pi = np.where(policy_pi==0, R0, R1)
            V_pi = R_pi + gamma * (((policy_pi==0)*P0.dot(V_pi) + (policy_pi==1)*P1.dot(V_pi)) * mask)
        Q0_pi = R0 + gamma*(P0.dot(V_pi)*mask)
        Q1_pi = R1 + gamma*(P1.dot(V_pi)*mask)
        new_pi = (Q1_pi>Q0_pi).astype(int)
        changes = int(np.sum(new_pi != policy_pi))
        policy_pi = new_pi
        loops = loop
        if rollout(policy_pi, wrapped, episodes=5) >= 500:
            break
    mpi_time = time.time() - t0
    # metrics
    agree = 100* np.mean(policy_vi==policy_pi)
    ret_vi = rollout(policy_vi, wrapped)
    ret_pi = rollout(policy_pi, wrapped)
    return dict(name=name, n_states=nS,
                vi_sweeps=sweep, vi_time=vi_time,
                mpi_loops=loops, mpi_time=mpi_time,
                agree=agree, ret_vi=ret_vi, ret_pi=ret_pi)

# ─── 1) GRID+ANGLE experiments ───────────────────────────────────
grids = [6,10,30,40]
angle_combos = [None,
    {'angular_center_resolution':0.02,'angular_outer_resolution':0.5},
    {'angular_center_resolution':0.05,'angular_outer_resolution':0.5},
    {'angular_center_resolution':0.02,'angular_outer_resolution':0.2},
    {'angular_center_resolution':0.05,'angular_outer_resolution':0.2},
]
results = []
for bins in grids:
    for combo in angle_combos:
        name = f"{bins}_{'u' if combo is None else 'nu'}"
        cfg = dict(position_bins=bins, velocity_bins=bins, angular_velocity_bins=bins)
        res = run_experiment(name, cfg, threshold_bins=gym.make('CartPole-v1').unwrapped.tau,
                             angle_params=combo)
        results.append(res)

# ─── 2) CONTROL-variable experiments ────────────────────────────
# baseline for other dims = 30, uniform angle
targets = ['position_bins','velocity_bins','angular_velocity_bins']
control_results = []
for var in targets:
    for val in [6,10,30,40]:
        name = f"cv_{var[:3]}_{val}"
        cfg = dict(position_bins=30, velocity_bins=30, angular_velocity_bins=30)
        cfg[var] = val
        res = run_experiment(name, cfg, threshold_bins=gym.make('CartPole-v1').unwrapped.tau)
        control_results.append(res)

# ─── 3) PRINT SUMMARY ───────────────────────────────────────────
def print_table(rows, title):
    print(f"\n--- {title} ---")
    hdr = ['name','states','VI sweeps','VI time','MPI loops','MPI time','agree%','ret_VI','ret_PI']
    fmt = ' '.join(['{:>8}']*len(hdr))
    print(fmt.format(*hdr))
    for r in rows:
        print(fmt.format(r['name'],r['n_states'],r['vi_sweeps'],f"{r['vi_time']:.2f}",
                         r['mpi_loops'],f"{r['mpi_time']:.2f}",f"{r['agree']:.1f}",
                         f"{r['ret_vi']:.1f}",f"{r['ret_pi']:.1f}"))

print_table(results, 'Grid x Angle Variations')
print_table(control_results, 'Control-Variable Study')


# ### Vanilla VI/PI

# In[3]:


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Cell ▸ grid-angle study (6 / 10 / 30)  +  VI / PI convergence      ║
# ╚══════════════════════════════════════════════════════════════════════╝
import time, numpy as np, matplotlib.pyplot as plt, gymnasium as gym, scipy.sparse as sp
from cartpole_wrapper import CartpoleWrapper

# ────── global settings ────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

gamma, theta_vi, max_vi_iter = 0.999, 1e-4, 500         # VI
eval_sweeps, pi_loops        = 10, 20                   # PI-eval & loops

# ────── single-configuration runner ────────────────────────────────────
def run_experiment(name, cfg, angle_params=None):
    if angle_params:
        cfg.update(angle_params)

    env      = gym.make("CartPole-v1")
    wrapped  = CartpoleWrapper(env, **cfg, threshold_bins=env.unwrapped.tau)
    P, nS    = wrapped.P, len(wrapped.P)

    # sparse transition matrices & reward vectors
    rows0, cols0, data0 = [], [], []      # ← each list distinct!
    rows1, cols1, data1 = [], [], []
    R0, R1   = np.zeros(nS), np.zeros(nS)
    done     = np.zeros(nS, dtype=bool)

    for s in range(nS):
        # action 0
        for p, s2, r, d in P[s][0]:
            rows0.append(s); cols0.append(s2); data0.append(p)
            R0[s] += p * r; done[s] |= d
        # action 1
        for p, s2, r, d in P[s][1]:
            rows1.append(s); cols1.append(s2); data1.append(p)
            R1[s] += p * r; done[s] |= d

    P0 = sp.csr_matrix((data0, (rows0, cols0)), shape=(nS, nS))
    P1 = sp.csr_matrix((data1, (rows1, cols1)), shape=(nS, nS))
    mask = (~done).astype(float)

    # ── Value Iteration ────────────────────────────────────────────────
    V = np.zeros(nS); delta_vi = []
    t0 = time.perf_counter()
    for sweep in range(1, max_vi_iter + 1):
        Q0 = R0 + gamma * (P0.dot(V) * mask)
        Q1 = R1 + gamma * (P1.dot(V) * mask)
        Vn = np.maximum(Q0, Q1)
        delta_vi.append(np.max(np.abs(Vn - V)))
        V = Vn
        if delta_vi[-1] < theta_vi:
            break
    vi_time, vi_sweeps = time.perf_counter() - t0, sweep
    policy_vi = (Q1 > Q0).astype(int)

    # ── Policy Iteration ───────────────────────────────────────────────
    pi = np.random.randint(0, 2, nS); V_pi = np.zeros(nS); delta_pi = []
    t1 = time.perf_counter()
    for it in range(pi_loops):
        # evaluation (Jacobi sweeps)
        for _ in range(eval_sweeps):
            V_old = V_pi.copy()
            R_pi  = np.where(pi == 0, R0, R1)
            V_pi  = R_pi + gamma * (((pi == 0) * P0.dot(V_pi) +
                                     (pi == 1) * P1.dot(V_pi)) * mask)
            if np.max(np.abs(V_pi - V_old)) < theta_vi:
                break
        delta_pi.append(np.max(np.abs(V_pi - V_old)))

        # improvement
        Q0 = R0 + gamma * (P0.dot(V_pi) * mask)
        Q1 = R1 + gamma * (P1.dot(V_pi) * mask)
        pi_new = (Q1 > Q0).astype(int)
        if np.array_equal(pi_new, pi):
            break
        pi = pi_new
    pi_time, pi_loops_eff = time.perf_counter() - t1, len(delta_pi)

    # quick rollout
    def rollout(pol, episodes=10):
        tot = 0.0
        for ep in range(episodes):
            s, _ = wrapped.reset(seed=SEED + ep)
            done = False
            while not done:
                a = int(pol[int(s)])
                s, r, term, trunc, _ = wrapped.step(a)
                done = term or trunc
                tot += r
        return tot / episodes

    return dict(
        name=name, n_states=nS,
        vi_sweeps=vi_sweeps, vi_time=vi_time,
        pi_loops=pi_loops_eff, pi_time=pi_time,
        agree=100 * np.mean(pi == policy_vi),
        ret_vi=rollout(policy_vi), ret_pi=rollout(pi),
        delta_vi=delta_vi, delta_pi=delta_pi
    )

# ────── grid / angle configurations ────────────────────────────────────
angle_combos = [
    None,
    dict(angular_center_resolution=0.02, angular_outer_resolution=0.5),
    dict(angular_center_resolution=0.05, angular_outer_resolution=0.5),
    dict(angular_center_resolution=0.02, angular_outer_resolution=0.2),
    dict(angular_center_resolution=0.05, angular_outer_resolution=0.2),
]

results = []
for bins in (6, 10, 30):                     # ← only 6 / 10 / 30
    cfg = dict(position_bins=bins,
               velocity_bins=bins,
               angular_velocity_bins=bins)
    # uniform
    results.append(run_experiment(f"{bins}_u", cfg.copy()))
    # non-uniform angle grids
    for i, combo in enumerate(angle_combos[1:], 1):
        results.append(run_experiment(f"{bins}_nu{i}", cfg.copy(), combo))

# ────── pretty table ──────────────────────────────────────────────────
hdr = ["name", "states", "VI sweeps", "VI time", "PI loops", "PI time",
       "agree%", "ret_VI", "ret_PI"]
print("\n--- Grid × Angle (6 / 10 / 30) ---")
print("{:>8} {:>8} {:>9} {:>8} {:>8} {:>8} {:>7} {:>8} {:>8}".format(*hdr))
for r in results:
    print("{name:>8} {n_states:>8} {vi_sweeps:>9} {vi_time:>8.2f} "
          "{pi_loops:>8} {pi_time:>8.2f} {agree:>7.1f} "
          "{ret_vi:>8.1f} {ret_pi:>8.1f}".format(**r))

# ────── convergence plots ─────────────────────────────────────────────
fig, (ax_vi, ax_pi) = plt.subplots(1, 2, figsize=(12, 4))

for r in results:
    sweeps = np.arange(1, len(r["delta_vi"]) + 1)
    ax_vi.semilogy(sweeps, r["delta_vi"], '-o', ms=3, label=r["name"])
ax_vi.set(title="VI convergence", xlabel="Sweep", ylabel="max |ΔV|")
ax_vi.grid(True, which="both", ls=":"); ax_vi.legend()

for r in results:
    loops = np.arange(1, len(r["delta_pi"]) + 1)
    ax_pi.semilogy(loops, r["delta_pi"], '-o', ms=3, label=r["name"])
ax_pi.set(title="PI convergence", xlabel="Loop", ylabel="max eval-error")
ax_pi.grid(True, which="both", ls=":"); ax_pi.legend()

plt.tight_layout(); plt.show()


# In[325]:


import time
import numpy as np
import gymnasium as gym
import scipy.sparse as sp
from cartpole_wrapper import CartpoleWrapper

# ─── 0) GLOBAL SETTINGS ─────────────────────────────────────────
SEED         = 42
np.random.seed(SEED)

gamma        = 0.999        # discount factor
theta_vi     = 1e-4         # VI tolerance
max_vi_iter  = 500          # max VI sweeps

eval_sweeps  = 10           # Jacobi sweeps per PI policy‐evaluation
pi_loops     = 20           # max PI loops

# ─── rollout helper ─────────────────────────────────────────────
def rollout(policy, wrapped, episodes=10):
    total = 0.0
    for _ in range(episodes):
        s, _ = wrapped.reset(seed=SEED)
        ep = 0.0
        for t in range(500):
            a = int(policy[int(s)])
            s, r, term, trunc, _ = wrapped.step(a)
            ep += r
            if term or trunc:
                break
        total += ep
    return total / episodes

# ─── single‐experiment runner ────────────────────────────────────
def run_experiment(name, cfg, threshold_bins, angle_params=None):
    # 1) Update cfg
    if angle_params:
        cfg.update(angle_params)
    cfg['threshold_bins'] = threshold_bins

    # 2) Build & wrap env
    env     = gym.make("CartPole-v1")
    wrapped = CartpoleWrapper(env, **cfg)
    P       = wrapped.P
    nS      = len(P)

    # 3) Build sparse transitions and reward vectors
    rows0, cols0, data0 = [], [], []
    rows1, cols1, data1 = [], [], []
    R0 = np.zeros(nS)
    R1 = np.zeros(nS)
    done = np.zeros(nS, dtype=bool)

    for s in range(nS):
        # action = 0
        for p, s2, r, d in P[s][0]:
            rows0.append(s)
            cols0.append(s2)
            data0.append(p)
            R0[s] += p * r
            done[s] |= d
        # action = 1
        for p, s2, r, d in P[s][1]:
            rows1.append(s)
            cols1.append(s2)
            data1.append(p)
            R1[s] += p * r
            done[s] |= d

    P0   = sp.csr_matrix((data0, (rows0, cols0)), shape=(nS, nS))
    P1   = sp.csr_matrix((data1, (rows1, cols1)), shape=(nS, nS))
    mask = (~done).astype(float)

    # ─── Value Iteration ─────────────────────────────────────────
    V        = np.zeros(nS)
    delta_vi = []
    t0       = time.time()
    for sweep in range(1, max_vi_iter + 1):
        Q0    = R0 + gamma * (P0.dot(V) * mask)
        Q1    = R1 + gamma * (P1.dot(V) * mask)
        V_new = np.maximum(Q0, Q1)
        d     = np.max(np.abs(V_new - V))
        delta_vi.append(d)
        V = V_new
        if d < theta_vi:
            break
    vi_time   = time.time() - t0
    policy_vi = (Q1 > Q0).astype(int)
    vi_sweeps = sweep

    # ─── Policy Iteration ────────────────────────────────────────
    policy_pi     = np.random.randint(0, 2, size=nS)  # independent start
    V_pi          = np.zeros(nS)
    delta_pi      = []
    t1            = time.time()
    pi_iter_count = 0

    for it in range(1, pi_loops + 1):
        # 1) full policy evaluation to θ_vi
        while True:
            V_old = V_pi.copy()
            R_pi  = np.where(policy_pi == 0, R0, R1)
            V_pi  = R_pi + gamma * (
                ((policy_pi == 0) * P0.dot(V_pi) + (policy_pi == 1) * P1.dot(V_pi))
                * mask
            )
            d_eval = np.max(np.abs(V_pi - V_old))
            if d_eval < theta_vi:
                delta_pi.append(d_eval)
                break

        # 2) policy improvement
        Q0_pi = R0 + gamma * (P0.dot(V_pi) * mask)
        Q1_pi = R1 + gamma * (P1.dot(V_pi) * mask)
        new_pi = (Q1_pi > Q0_pi).astype(int)

        pi_iter_count = it
        if np.all(new_pi == policy_pi):
            break
        policy_pi = new_pi

    pi_time  = time.time() - t1

    # ─── Metrics ────────────────────────────────────────────────
    agree  = 100.0 * np.mean(policy_vi == policy_pi)
    ret_vi = rollout(policy_vi, wrapped)
    ret_pi = rollout(policy_pi, wrapped)

    return dict(
        name      = name,
        n_states  = nS,
        vi_sweeps = vi_sweeps,
        vi_time   = vi_time,
        pi_loops  = pi_iter_count,
        pi_time   = pi_time,
        agree     = agree,
        ret_vi    = ret_vi,
        ret_pi    = ret_pi,
        delta_vi  = delta_vi,
        delta_pi  = delta_pi,
        policy_vi = policy_vi,
        policy_pi = policy_pi
    )


# ─── 1) GRID+ANGLE experiments ───────────────────────────────────
grids = [6, 10, 30, 40]
angle_combos = [
    None,
    {'angular_center_resolution':0.02,'angular_outer_resolution':0.5},
    {'angular_center_resolution':0.05,'angular_outer_resolution':0.5},
    {'angular_center_resolution':0.02,'angular_outer_resolution':0.2},
    {'angular_center_resolution':0.05,'angular_outer_resolution':0.2},
]

results = []
for i, combo in enumerate(angle_combos):
    if combo is None:
        name = f"{bins}_u"
    else:
        name = f"{bins}_nu{i}"    # now nu1, nu2, nu3, nu4
        cfg = dict(position_bins=bins,
                   velocity_bins=bins,
                   angular_velocity_bins=bins)
        results.append(
            run_experiment(
                name=name,
                cfg=cfg,
                threshold_bins=gym.make("CartPole-v1").unwrapped.tau,
                angle_params=combo
            )
        )

# ─── 2) CONTROL-variable experiments ────────────────────────────
targets = ['position_bins','velocity_bins','angular_velocity_bins']
control_results = []
for var in targets:
    for val in [6,10,30,40]:
        name = f"cv_{var[:3]}_{val}"
        cfg = dict(position_bins=30,
                   velocity_bins=30,
                   angular_velocity_bins=30)
        cfg[var] = val
        control_results.append(
            run_experiment(
                name=name,
                cfg=cfg,
                threshold_bins=gym.make("CartPole-v1").unwrapped.tau
            )
        )

# ─── 3) PRINT SUMMARY ────────────────────────────────────────────
def print_table(rows, title):
    print(f"\n--- {title} ---")
    hdr = ['name','states','VI sweeps','VI time','PI loops','PI time','agree%','ret_VI','ret_PI']
    fmt = ' '.join(['{:>8}'] * len(hdr))
    print(fmt.format(*hdr))
    for r in rows:
        print(fmt.format(
            r['name'],
            r['n_states'],
            r['vi_sweeps'],
            f"{r['vi_time']:.2f}",
            r['pi_loops'],
            f"{r['pi_time']:.2f}",
            f"{r['agree']:.1f}",
            f"{r['ret_vi']:.1f}",
            f"{r['ret_pi']:.1f}"
        ))

print_table(results, 'Grid x Angle Variations')
print_table(control_results, 'Control-Variable Study')


# In[382]:


import numpy as np
import matplotlib.pyplot as plt

def _safe_semilogy(ax, x, y, *args, **kw):
    """semilogy that skips or repairs non-positive y-values."""
    mask = y > 0
    if not np.any(mask):                # all zeros → nothing to plot
        ax.text(0.5, 0.5, "all ΔV ≤ 0", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="crimson")
        return
    # choose ONE of the following strategies …
    # Strategy A – drop invalid points:
    ax.semilogy(x[mask], y[mask], *args, **kw)
    # Strategy B – or push them up to ε:
    # eps = 1e-15
    # y_safe = np.where(mask, y, eps)
    # ax.semilogy(x, y_safe, *args, **kw)

def plot_convergence(res_dict, title_suffix=""):
    name  = res_dict['name']
    d_vi  = np.asarray(res_dict['delta_vi'], dtype=float)
    d_pi  = np.asarray(res_dict['delta_pi'], dtype=float)

    fig, (ax_vi, ax_pi) = plt.subplots(1, 2, figsize=(10, 4))

    sweeps = np.arange(1, len(d_vi)+1)
    loops  = np.arange(1, len(d_pi)+1)

    _safe_semilogy(ax_vi, sweeps, d_vi, 'o-', lw=1.5, color='C0')
    ax_vi.set(xlabel="VI sweep", ylabel="max |ΔV|",
              title=f"VI convergence {title_suffix}")
    ax_vi.grid(True, which='both', ls=':')

    _safe_semilogy(ax_pi, loops, d_pi, 'o-', lw=1.5, color='C1')
    ax_pi.set(xlabel="PI evaluation sweep", ylabel="max |ΔV|",
              title=f"PI convergence {title_suffix}")
    ax_pi.grid(True, which='both', ls=':')

    fig.suptitle(f"Experiment: {name}", y=1.03, fontsize=14)
    plt.tight_layout(); plt.show()


# In[ ]:


# ─── 4) Print per‐grid “nu” tables without rerunning the experiments ────
for grid in [6, 10, 30]:
    # grab only the “<grid>_nu*” runs
    subset = [r for r in results if r["name"].startswith(f"{grid}_nu")]
    if not subset:
        continue
    print_table(subset, f"Grid x Angle Variations (grid={grid})")


# In[ ]:


import matplotlib.pyplot as plt

# pick out the 40-bin uniform result
res_40u = next(r for r in results if r["name"] == "40_u")

# x-axis for VI is simply sweep count 1,2,…,len(delta_vi)
vi_x = np.arange(1, len(res_40u["delta_vi"]) + 1)

# x-axis for PI: we did one full evaluation per PI loop,
# but each evaluation itself is eval_sweeps Jacobi backups,
# so we cumulate them to line up with the number of "backups".
pi_x = np.cumsum([eval_sweeps] * len(res_40u["delta_pi"]))

plt.figure(figsize=(6,4))
plt.semilogy(vi_x,    res_40u["delta_vi"], label="VI ΔV∞",    lw=2)
plt.semilogy(pi_x,    res_40u["delta_pi"], label="PI ΔV∞ (per eval)", lw=2, ls="--")
plt.xlabel("Sweeps / Jacobi backups")
plt.ylabel("max |V_new − V_old|")
plt.title("Convergence on 40-bin uniform grid")
plt.legend()
plt.tight_layout()
plt.show()


# In[270]:


# ─── Cell: VI vs. PI Convergence Curves ─────────────────────────

# assumes: for one representative config (e.g. bins=30, uniform),
# you have arrays `delta_vi` of length vi_sweeps holding max|V_new-V_old|
# and `delta_pi` of length pi_loops holding max|V_new-V_old| at each eval step.
# If you didn’t collect them, modify your loops to append those.

import matplotlib.pyplot as plt

# Example placeholders—replace with your actual recorded lists:
# delta_vi   = [...]
# delta_pi   = [...]

plt.figure(figsize=(6,4))
plt.semilogy(delta_vi, label="VI ΔV max")
plt.semilogy([i*eval_sweeps for i in range(len(delta_pi))],
             delta_pi, label="PI ΔV max (per eval→conv)")
plt.title("Convergence: VI vs. PI")
plt.xlabel("Sweep / Total Jacobi backups")
plt.ylabel("max |V_new - V_old| (log scale)")
plt.legend()
plt.tight_layout()
plt.show()


# In[ ]:


# ─── Cell: Discretization Cost vs. Accuracy ────────────────────

import matplotlib.pyplot as plt
import numpy as np

# from your results lists:
bins = np.array([6,10,30,40])
states = np.array([r['n_states'] for r in results[0:len(bins)]])
vi_time = np.array([r['vi_time'] for r in results[0:len(bins)]])
pi_time = np.array([r['pi_time'] for r in results[0:len(bins)]])
ret     = np.array([r['ret_vi'] for r in results[0:len(bins)]])

fig, ax1 = plt.subplots(figsize=(6,4))
ax1.plot(states, vi_time, '-o', label='VI time')
ax1.plot(states, pi_time, '-s', label='PI time')
ax1.set(xlabel='# states', ylabel='time (s)', xscale='log', yscale='log')
ax1.legend(loc='upper left')

ax2 = ax1.twinx()
ax2.plot(states, ret, 'k--^', label='return')
ax2.set(ylabel='return', xscale='log')
ax2.legend(loc='lower right')

plt.title("Cost vs. Performance by Discretization")
plt.tight_layout()
plt.show()


# ## Carpole SARSA (1-step/plain & trace)

# In[25]:


import argparse
import random
import numpy as np
import gymnasium as gym
from cartpole_wrapper import CartpoleWrapper

# ──────────────────────────────────────────────────────────────────────────────
# Plain SARSA with CartpoleWrapper discretisation (only change from original)
# ──────────────────────────────────────────────────────────────────────────────
SEED      = 42
np.random.seed(SEED)
random.seed(SEED)

gamma     = 0.999
alpha     = 0.15
epsilon0  = 1.0
epsilon_min = 0.02
epsilon_decay = 0.995
num_episodes = 10000

def train_sarsa(num_episodes=num_episodes):
    # build wrapped environment with identical bin counts to original
    env = gym.make("CartPole-v1")
    tau = env.unwrapped.tau
    wrapped = CartpoleWrapper(
        env,
        position_bins=6,
        velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=tau
    )
    nS = len(wrapped.P)
    nA = env.action_space.n
    Q  = np.zeros((nS, nA), dtype=np.float32)
    ep_returns = []

    for ep in range(num_episodes):
        # reset returns discrete state
        s, _ = wrapped.reset(seed=None)
        # epsilon schedule
        eps = max(epsilon_min, epsilon0 * (epsilon_decay ** ep))
        # initial action
        a = random.randrange(nA) if random.random() < eps else int(np.argmax(Q[s]))

        done, G = False, 0.0
        while not done:
            # step in wrapped MDP
            s2, r, terminated, truncated, _ = wrapped.step(a)
            done = terminated or truncated
            G += r

            # next action
            if random.random() < eps:
                a2 = random.randrange(nA)
            else:
                a2 = int(np.argmax(Q[s2]))

            # SARSA update
            td_target = r + gamma * Q[s2, a2] * (not done)
            Q[s, a] += alpha * (td_target - Q[s, a])

            s, a = s2, a2

        ep_returns.append(G)
        if (ep + 1) % 500 == 0:
            avg500 = np.mean(ep_returns[-500:])
            print(f"Episode {ep+1:5d} │ last-500 avg return = {avg500:6.2f}")

    return Q, wrapped, ep_returns


def run_policy(Q, wrapped, render=False, n_episodes=5):
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    scores = []
    for _ in range(n_episodes):
        s, _ = wrapped.reset(seed=None)
        done, G = False, 0.0
        while not done:
            a, (s, r, terminated, truncated, _) = int(np.argmax(Q[s])), wrapped.step(int(np.argmax(Q[s])))
            done = terminated or truncated
            G += r
        scores.append(G)
    env.close()
    print(f"Policy test – mean return over {n_episodes} episodes: {np.mean(scores):.1f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Render greedy policy")
    args, _ = parser.parse_known_args()

    Q, wrapped, returns = train_sarsa()
    run_policy(Q, wrapped, render=args.render)


# In[260]:


# ---------------------------------------------------------------
# SARSA(λ) on CartPole-v1   –– 5-seed average + 3 ε-schedules
# ---------------------------------------------------------------
import random, itertools
from collections import defaultdict

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from cartpole_wrapper import CartpoleWrapper   # your earlier helper

# ───────────────────────────────────────────────────────────────
# 0)  Global hyper-parameters
# ───────────────────────────────────────────────────────────────
SEEDS          = [0, 1, 2, 3, 4]    # averaged over these
NUM_EPISODES   = 10_000
GAMMA          = 0.999
ALPHA          = 0.15
LAMBDA_PLAIN   = 0.0                # SARSA(0)
LAMBDA_TRACE   = 0.8                # ← tune as you like

# ϵ-greedy schedules ------------------------------------------------
EPS0, EPS_MIN, EPS_DECAY = 1.0, 0.02, 0.995       # for exp schedule
def epsilon(ep: int, kind: str = "exp") -> float:
    if kind == "exp":
        return max(EPS_MIN, EPS0 * (EPS_DECAY ** ep))
    if kind == "linear":
        return max(EPS_MIN, EPS0 - (EPS0 - EPS_MIN) * ep / 1000)
    if kind == "constant":
        return EPS0
    raise ValueError(kind)

# reproducibility helper -------------------------------------------
def seed_everything(seed: int):
    random.seed(seed);  np.random.seed(seed);  torch.manual_seed(seed)

# ───────────────────────────────────────────────────────────────
# 1)  One training run  (λ passed as argument)
# ───────────────────────────────────────────────────────────────
def run_sarsa_lambda(seed: int, lam: float, eps_sched: str):
    """Return Q, wrapper, raw-return list, visit-dict for ONE seed."""
    seed_everything(seed)

    env      = gym.make("CartPole-v1")
    wrapped  = CartpoleWrapper(
        env,
        position_bins=6, velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=env.unwrapped.tau,
    )
    nS, nA   = len(wrapped.P), env.action_space.n

    Q        = np.zeros((nS, nA),   np.float32)
    E        = np.zeros_like(Q)            # eligibility traces
    returns  = []
    visits   = defaultdict(int)

    for ep in range(NUM_EPISODES):
        E.fill(0)                          # reset traces each episode
        s, _ = wrapped.reset(seed=None)    # new start state
        a    = random.randrange(nA)        # purely random 1st action
        done = False;    G = 0.0

        while not done:
            visits[s] += 1
            s2, r, term, trunc, _ = wrapped.step(a)
            done  = term or trunc
            G    += r

            # next action (ϵ-greedy on *current* Q)
            eps  = epsilon(ep, eps_sched)
            a2   = (random.randrange(nA) if random.random() < eps
                    else int(Q[s2].argmax()))

            # -------- SARSA(λ) update ---------
            delta  = r + GAMMA * Q[s2, a2] * (not done) - Q[s, a]
            E     *= GAMMA * lam
            E[s, a] += 1.0
            Q      += ALPHA * delta * E
            # ----------------------------------

            s, a = s2, a2

        returns.append(G)

    return Q, wrapped, returns, visits

# ───────────────────────────────────────────────────────────────
# 2)  Five-seed wrapper
# ───────────────────────────────────────────────────────────────
def averaged_run(lam: float):
    """Run all three ε-schedules, each averaged over SEEDS."""
    mean_R, std_R = {}, {}
    final_Q       = {}
    any_wrapper   = {}   # keep one wrapper per schedule for plotting
    vis_agg       = {}   # aggregated visitation counts

    for eps_sched in ("exp", "linear", "constant"):
        runs = []
        visit_tot = defaultdict(int)

        for sd in SEEDS:
            Q, w, R, V = run_sarsa_lambda(sd, lam, eps_sched)
            runs.append(R)
            for k,v in V.items(): visit_tot[k] += v   # aggregate

            # keep Q/wrapper from first seed (for heat-maps later)
            if sd == SEEDS[0]:
                final_Q[eps_sched] = Q
                any_wrapper[eps_sched] = w

        # pad shorter lists (if any) so we can stack
        max_len = max(len(r) for r in runs)
        runs = [r + [r[-1]]*(max_len-len(r)) for r in runs]   # right-pad
        arr  = np.vstack(runs)
        mean_R[eps_sched] = arr.mean(axis=0)
        std_R [eps_sched] = arr.std(axis=0)
        vis_agg[eps_sched] = visit_tot

    return mean_R, std_R, final_Q, any_wrapper, vis_agg

# ───────────────────────────────────────────────────────────────
# 3)  Plotting helpers
# ───────────────────────────────────────────────────────────────
def plot_learning_curves(meanR, stdR, title_suffix=""):
    plt.figure(figsize=(10,4))
    for lbl in meanR:
        mu, sig = meanR[lbl], stdR[lbl]
        x = np.arange(len(mu))
        plt.plot(x, mu, label=lbl)
        plt.fill_between(x, mu-sig, mu+sig, alpha=.2)
    plt.xlabel("Episode");  plt.ylabel("Return")
    plt.title(f"SARSA{title_suffix}: 5-seed mean ± 1 sd")
    plt.legend();  plt.tight_layout();  plt.show()

def _disc(wrapper):
    # pull DiscretizedCartPole object from transform_obs closure
    for cell in wrapper.transform_obs.__closure__:
        if hasattr(cell.cell_contents, "position_bins"):   # crude signature
            return cell.cell_contents
    raise RuntimeError("Discretizer not found")

def plot_visitation(visits, wrapper, title):
    disc = _disc(wrapper)
    dims = (disc.position_bins,
            disc.velocity_bins,
            len(disc.angle_bins),
            disc.angular_velocity_bins)
    pos_bins, _, ang_bins, _ = dims
    heat = np.zeros((pos_bins, ang_bins), float)
    for s,c in visits.items():
        pos_i, _, ang_i, _ = np.unravel_index(s, dims)
        heat[pos_i, ang_i] += c
    sns.heatmap(np.flipud(heat.T), cmap="viridis",
                cbar_kws={"label":"Visit count"})
    plt.xlabel("Position bin"); plt.ylabel("Angle bin")
    plt.title(title); plt.tight_layout(); plt.show()

def plot_policy(Q, wrapper, title):
    disc = _disc(wrapper)
    dims = (disc.position_bins,
            disc.velocity_bins,
            len(disc.angle_bins),
            disc.angular_velocity_bins)
    pos_bins, _, ang_bins, _ = dims
    pol  = np.zeros((pos_bins, ang_bins), int)
    cnt  = np.zeros_like(pol)
    for s in range(Q.shape[0]):
        pos_i, _, ang_i, _ = np.unravel_index(s, dims)
        pol [pos_i, ang_i] += int(Q[s].argmax())
        cnt [pos_i, ang_i] += 1
    pol = np.round(pol / np.maximum(cnt,1))
    sns.heatmap(np.flipud(pol.T), cmap="coolwarm", vmin=0, vmax=1,
                cbar_kws={"label":"Greedy action (0=Left, 1=Right)"})
    plt.xlabel("Position bin"); plt.ylabel("Angle bin")
    plt.title(title); plt.tight_layout(); plt.show()

# ───────────────────────────────────────────────────────────────
# 4)  Main run
# ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # A) plain SARSA (λ = 0)
    mean0, std0, Q0, W0, V0 = averaged_run(LAMBDA_PLAIN)
    plot_learning_curves(mean0, std0, title_suffix="(λ=0)")

    # B) SARSA(λ) with traces
    meanT, stdT, QT, WT, VT = averaged_run(LAMBDA_TRACE)
    plot_learning_curves(meanT, stdT, title_suffix=f"(λ={LAMBDA_TRACE})")

    # ---- illustrative heat-maps (using exp-schedule, λ-trace run) ----
    plot_visitation(VT["exp"], WT["exp"],
                    f"SARSA(λ={LAMBDA_TRACE}) – visitation map (exp-ϵ)")
    plot_policy(QT["exp"], WT["exp"],
                f"SARSA(λ={LAMBDA_TRACE}) – greedy policy (exp-ϵ)")


# In[2]:


import argparse
import random
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import gymnasium as gym
from cartpole_wrapper import CartpoleWrapper

# ───────────────────────────────────────────────────────────────
# 0) Global settings & hyperparams
# ───────────────────────────────────────────────────────────────
SEED           = 42
gamma          = 0.999
alpha          = 0.15
epsilon0       = 1.0
epsilon_min    = 0.02
epsilon_decay  = 0.995
num_episodes   = 10000        # shorter for a quick demo
ma_window      = 100         # moving‐average window

# Fix all RNGs
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ───────────────────────────────────────────────────────────────
# 1) ε‐schedules
# ───────────────────────────────────────────────────────────────
def get_epsilon(ep, schedule="exp"):
    if schedule == "exp":
        return max(epsilon_min, epsilon0 * (epsilon_decay ** ep))
    elif schedule == "linear":
        # linear decay from ε0 to ε_min over 1000 eps
        return max(epsilon_min, epsilon0 - (epsilon0 - epsilon_min) * (ep / 1000))
    elif schedule == "constant":
        return epsilon0
    else:
        raise ValueError(f"Unknown schedule {schedule!r}")

# ───────────────────────────────────────────────────────────────
# 2) Single‐run SARSA trainer
# ───────────────────────────────────────────────────────────────
def train_sarsa(schedule="exp"):
    env = gym.make("CartPole-v1")
    tau = env.unwrapped.tau
    wrapped = CartpoleWrapper(
        env,
        position_bins=6, velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=tau
    )
    nS = len(wrapped.P)
    nA = env.action_space.n

    Q       = np.zeros((nS, nA), dtype=np.float32)
    returns = []
    visits   = defaultdict(int)

    for ep in range(num_episodes):
        s, _ = wrapped.reset(seed=SEED)
        eps   = get_epsilon(ep, schedule)
        a     = random.randrange(nA) if random.random() < eps else int(np.argmax(Q[s]))

        done, G = False, 0.0
        while not done:
            visits[s] += 1
            s2, r, term, trunc, _ = wrapped.step(a)
            done = term or trunc
            G   += r

            eps = get_epsilon(ep, schedule)
            a2  = random.randrange(nA) if random.random() < eps else int(np.argmax(Q[s2]))

            Q[s,a] += alpha * ((r + gamma * Q[s2,a2] * (not done)) - Q[s,a])
            s, a    = s2, a2

        returns.append(G)
        if (ep+1) % 500 == 0:
            avg500 = np.mean(returns[-500:])
            print(f"[{schedule:7s}] Ep {ep+1:5d} │ last-500 avg R = {avg500:6.2f}")

    return Q, wrapped, returns, visits

# ───────────────────────────────────────────────────────────────
# 3) Plotting utilities
# ───────────────────────────────────────────────────────────────
def plot_learning_curves(all_returns):
    plt.figure(figsize=(12,4))

    # (a) raw returns
    plt.subplot(1,2,1)
    for name, R in all_returns.items():
        plt.plot(R, label=name)
    plt.xlabel("Episode"); plt.ylabel("Return")
    plt.title("Raw SARSA returns"); plt.legend()

    # (b) moving average
    plt.subplot(1,2,2)
    for name, R in all_returns.items():
        ma = np.convolve(R, np.ones(ma_window)/ma_window, mode="valid")
        plt.plot(np.arange(len(ma))+ma_window-1, ma, label=name)
    plt.xlabel("Episode"); plt.ylabel(f"MA{ma_window} Return")
    plt.title("Moving-average returns"); plt.legend()

    plt.tight_layout()
    plt.show()

def _get_discretizer(wrapper):
    for cell in wrapper.transform_obs.__closure__:
        obj = cell.cell_contents
        if hasattr(obj, "position_bins") and hasattr(obj, "velocity_bins"):
            return obj
    raise RuntimeError("Discretizer not found")

def plot_visitation_heatmap(visit_counts, wrapper):
    disc = _get_discretizer(wrapper)
    dims = (
        disc.position_bins,
        disc.velocity_bins,
        len(disc.angle_bins),
        disc.angular_velocity_bins
    )
    pos_bins, _, ang_bins, _ = dims

    heat = np.zeros((pos_bins, ang_bins), dtype=float)
    for s, cnt in visit_counts.items():
        pos_i, vel_i, ang_i, angvel_i = np.unravel_index(s, dims)
        heat[pos_i, ang_i] += cnt

    # flipud so that bin‐0 is at bottom
    sns.heatmap(np.flipud(heat.T), cmap="viridis", cbar_kws={"label":"Visit count"})
    plt.xlabel("Position bin"); plt.ylabel("Angle bin")
    plt.title("State Visitation Heatmap")
    plt.tight_layout()
    plt.show()

def plot_policy_heatmap(Q, wrapper):
    disc = _get_discretizer(wrapper)
    dims = (
        disc.position_bins,
        disc.velocity_bins,
        len(disc.angle_bins),
        disc.angular_velocity_bins
    )
    pos_bins, _, ang_bins, _ = dims

    policy = np.zeros((pos_bins, ang_bins), int)
    for s in range(Q.shape[0]):
        pos_i, vel_i, ang_i, angvel_i = np.unravel_index(s, dims)
        policy[pos_i, ang_i] = int(np.argmax(Q[s]))

    sns.heatmap(np.flipud(policy.T), cmap="coolwarm", vmin=0, vmax=1,
                cbar_kws={"label":"Action (0=Left, 1=Right)"})
    plt.xlabel("Position bin"); plt.ylabel("Angle bin")
    plt.title("Greedy Policy Heatmap")
    plt.tight_layout()
    plt.show()

# ───────────────────────────────────────────────────────────────
# 4)  Main: training + plots  (linear vs exponential exploration)
# ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1️⃣  Train once per ε-schedule
    Q_exp, wrap_exp, Ret_exp, V_exp = train_sarsa("exp")
    Q_lin, wrap_lin, Ret_lin, V_lin = train_sarsa("linear")
    Q_cst, wrap_cst, Ret_cst, V_cst = train_sarsa("constant")

    # 2️⃣  Learning curves (unchanged)
    plot_learning_curves({
        "exp-ε":    Ret_exp,
        "linear-ε": Ret_lin,
        "const-ε":  Ret_cst
    })

    # 3️⃣  Visitation heat-maps: linear vs exponential
    plt.figure(figsize=(11, 5))

    for i, (title, visits, wrapper) in enumerate(
        [("Exponential ε-decay", V_exp, wrap_exp),
         ("Linear ε-decay",      V_lin, wrap_lin)], 1):

        # --- build 2-D position×angle grid -----------------------------------
        disc = _get_discretizer(wrapper)
        dims = (disc.position_bins,
                disc.velocity_bins,
                len(disc.angle_bins),
                disc.angular_velocity_bins)
        pos_bins, _, ang_bins, _ = dims

        heat = np.zeros((pos_bins, ang_bins), float)
        for s, cnt in visits.items():
            pos_i, vel_i, ang_i, angvel_i = np.unravel_index(s, dims)
            heat[pos_i, ang_i] += cnt          # aggregate over hidden dims

        heat = np.flipud(heat.T)               # bin-0 at bottom (y-axis)

        # --- plot ------------------------------------------------------------
        ax = plt.subplot(1, 2, i)
        sns.heatmap(heat,
                    cmap="viridis",
                    cbar=(i == 2),             # share one colour-bar (right)
                    cbar_kws={"label": "visit count"})
        ax.set_xlabel("Position bin")
        ax.set_ylabel("Angle bin")
        ax.set_title(title)

    plt.suptitle("State-visitation coverage after 10 000 episodes",
                 y=1.03, fontsize=13)
    plt.tight_layout()
    plt.show()


# In[73]:


import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import gymnasium as gym
from collections import defaultdict
from cartpole_wrapper import CartpoleWrapper

# ───────────────────────────────────────────────────────────────
# 0) Global settings & hyperparams
# ───────────────────────────────────────────────────────────────
SEED         = 42
gamma        = 0.999
alpha        = 0.15
epsilon0     = 1.0
epsilon_min  = 0.02
num_episodes = 20_000
ma_window    = 100      # for smoothing the convergence curves

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ───────────────────────────────────────────────────────────────
# 1) ε‐schedules
# ───────────────────────────────────────────────────────────────
def get_epsilon(ep, schedule="exp"):
    if schedule == "exp":
        # geometric decay from ε0 down to ε_min over num_episodes
        return max(epsilon_min,
                   epsilon0 * ((epsilon_min/epsilon0) ** (ep/num_episodes)))
    elif schedule == "linear":
        # linear decay over num_episodes
        return max(epsilon_min,
                   epsilon0 - (epsilon0 - epsilon_min) * (ep / num_episodes))
    else:
        return epsilon0

# ───────────────────────────────────────────────────────────────
# 2) Single‐run SARSA trainer (tracks per‐episode ΔQ)
# ───────────────────────────────────────────────────────────────
def train_sarsa(schedule="exp"):
    env = gym.make("CartPole-v1")
    tau = env.unwrapped.tau
    wrapped = CartpoleWrapper(
        env,
        position_bins=6, velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=tau
    )
    nS = len(wrapped.P)
    nA = env.action_space.n

    Q        = np.zeros((nS, nA), dtype=np.float32)
    deltas   = []     # absolute max ΔQ this episode
    rel_delt = []     # normalized by max |Q|

    for ep in range(num_episodes):
        Q_old = Q.copy()
        s, _  = wrapped.reset(seed=SEED+ep)
        eps   = get_epsilon(ep, schedule)
        a     = (random.randrange(nA)
                 if random.random() < eps
                 else int(Q[s].argmax()))

        done = False
        while not done:
            s2, r, term, trunc, _ = wrapped.step(a)
            done   = term or trunc
            eps    = get_epsilon(ep, schedule)
            a2     = (random.randrange(nA)
                      if random.random() < eps
                      else int(Q[s2].argmax()))

            old_q    = Q[s,a]
            Q[s,a]  += alpha * (r + gamma * Q[s2,a2]*(not done) - old_q)
            s, a     = s2, a2

        # record max-change this episode
        abs_delta = np.max(np.abs(Q - Q_old))
        max_q     = np.max(np.abs(Q)) if np.any(Q) else 1.0
        deltas.append(abs_delta)
        rel_delt.append(abs_delta / max_q)

        if (ep+1) % 2000 == 0:
            print(f"[{schedule:7s}] Ep {ep+1:5d} │ max-ΔQ={abs_delta:.4f}  rel={rel_delt[-1]:.4f}")

    env.close()
    return deltas, rel_delt

# ───────────────────────────────────────────────────────────────
# 3) Run & plot
# ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    d_abs_exp, d_rel_exp = train_sarsa("exp")
    d_abs_lin, d_rel_lin = train_sarsa("linear")

    # smooth the relative-deltas
    def moving_avg(x, w):
        return np.convolve(x, np.ones(w)/w, mode="valid")

    ma_exp = moving_avg(d_rel_exp, ma_window)
    ma_lin = moving_avg(d_rel_lin, ma_window)
    xs     = np.arange(len(ma_exp)) + ma_window - 1

    plt.figure(figsize=(8,4))
    plt.semilogy(xs, ma_exp, label="exp-ε",   linewidth=2)
    plt.semilogy(xs, ma_lin, label="linear-ε", linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel(r"smoothed $\max|\Delta Q|/\max|Q|$")
    plt.title("SARSA convergence: linear vs. exponential ε-decay")
    plt.legend()
    plt.grid(which="both", linestyle=":")
    plt.tight_layout()
    plt.show()


# ## Carpole SARSA different discretizations

# In[ ]:


"""
CartPole – Plain SARSA  vs  True-online SARSA(λ)
5-seed average · multiple discretisations
"""
import random, numpy as np, gymnasium as gym, matplotlib.pyplot as plt
from cartpole_wrapper import CartpoleWrapper
from pathlib import Path                    # (auto-creates fig folder)

# ─── GLOBAL HYPER-PARAMETERS ────────────────────────────────────
BASE_SEED  = 42                    # will use BASE_SEED + seed_id
SEEDS      = range(5)              # 0-4  → five runs
GAMMA      = 0.999
ALPHA      = 0.15
EPS0, EPS_MIN, EPS_DEC = 1.0, 0.02, 0.995
EPISODES   = 10_000
MAX_STEPS  = 500
LAMBDA     = 0.8
MA_WIN     = 500                   # moving-average window

# (label , position_bins , velocity_bins , angular_velocity_bins)
DISCRETISATIONS = [
    ("coarse" ,  6,  6,  6),
    ("medium" , 10, 10, 10),
    ("fine"   , 30, 30, 30),
    ("refined", 40, 40, 40)
]

# ─── helpers ────────────────────────────────────────────────────
def eps_greedy(Qrow, eps):
    return random.randrange(len(Qrow)) if random.random() < eps else int(Qrow.argmax())

def moving_avg(x, w):
    return np.convolve(x, np.ones(w)/w, mode="valid")

def make_wrapper(pb, vb, ab):
    env = gym.make("CartPole-v1")
    return CartpoleWrapper(
        env,
        position_bins=pb,
        velocity_bins=vb,
        angular_velocity_bins=ab,
        threshold_bins=env.unwrapped.tau
    )

# ─── Plain SARSA (one run) ──────────────────────────────────────
def run_plain_sarsa(wrapped, seed):
    random.seed(seed); np.random.seed(seed)
    nS, nA = len(wrapped.P), 2
    Q = np.zeros((nS, nA)); returns = np.zeros(EPISODES)
    for ep in range(EPISODES):
        eps = max(EPS_MIN, EPS0 * (EPS_DEC ** ep))
        s, _ = wrapped.reset(seed=seed + ep); a = eps_greedy(Q[s], eps)
        G = 0
        for _ in range(MAX_STEPS):
            s2, r, term, trunc, _ = wrapped.step(a); G += r
            a2 = eps_greedy(Q[s2], eps)
            Q[s, a] += ALPHA * (r + GAMMA * Q[s2, a2] * (not (term or trunc)) - Q[s, a])
            s, a = s2, a2
            if term or trunc: break
        returns[ep] = G
    return returns

# ─── TO-SARSA(λ) (one run) ──────────────────────────────────────
def run_to_sarsa_lambda(wrapped, seed):
    random.seed(seed); np.random.seed(seed)
    nS, nA = len(wrapped.P), 2
    Q = np.zeros((nS, nA)); returns = np.zeros(EPISODES)
    for ep in range(EPISODES):
        eps = max(EPS_MIN, EPS0 * (EPS_DEC ** ep))
        E = np.zeros_like(Q); q_old = 0
        s, _ = wrapped.reset(seed=seed + ep); a = eps_greedy(Q[s], eps)
        G = 0
        for _ in range(MAX_STEPS):
            s2, r, term, trunc, _ = wrapped.step(a); G += r
            a2 = eps_greedy(Q[s2], eps)
            q, q_next = Q[s, a], Q[s2, a2]
            δ = r + GAMMA * q_next * (not (term or trunc)) - q

            E[s, a] += 1 - ALPHA * GAMMA * LAMBDA * E[s, a]
            Q += ALPHA * (δ + q - q_old) * E
            Q[s, a] -= ALPHA * (q - q_old)
            q_old = q_next
            E *= GAMMA * LAMBDA

            s, a = s2, a2
            if term or trunc: break
        returns[ep] = G
    return returns

# ─── MAIN loop ──────────────────────────────────────────────────
summary_rows = []
figdir = Path("fig") ; figdir.mkdir(exist_ok=True)

for label, pb, vb, ab in DISCRETISATIONS:
    print(f"\n=== {label.upper()} grid (pos={pb}, vel={vb}, ang_vel={ab}) ===")
    wrapped = make_wrapper(pb, vb, ab)

    # run five seeds
    plain_runs = []
    lambda_runs = []
    for i in SEEDS:
        plain_runs.append(run_plain_sarsa(wrapped, BASE_SEED + i * 1234))
        lambda_runs.append(run_to_sarsa_lambda(wrapped, BASE_SEED + i * 1234 + 99))

    plain_runs = np.vstack(plain_runs)   # shape (5, EPISODES)
    lambda_runs= np.vstack(lambda_runs)

    # mean & SEM
    m_plain, sem_plain   = plain_runs.mean(0),  plain_runs.std(0, ddof=1) / np.sqrt(len(SEEDS))
    m_lambda, sem_lambda = lambda_runs.mean(0), lambda_runs.std(0, ddof=1) / np.sqrt(len(SEEDS))

    # moving-average for plotting
    ma_plain  = moving_avg(m_plain,  MA_WIN)
    ma_lambda = moving_avg(m_lambda, MA_WIN)
    steps_ma  = np.arange(MA_WIN-1, EPISODES)

    plt.figure(figsize=(9,5))
    plt.plot(steps_ma, ma_plain,  label="Plain SARSA")
    plt.plot(steps_ma, ma_lambda, label=f"TO-SARSA(λ={LAMBDA})", ls="--")
    plt.xlabel("Episode"); plt.ylabel(f"{MA_WIN}-ep MA return")
    plt.title(f"{label.capitalize()} grid  (5-seed mean)")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(figdir / f"{label}_learning_curve.png", dpi=150)
    plt.show()

    # gather final-500 statistics (mean ± SEM over seeds)
    last_p = plain_runs[:, -500:].mean(1)
    last_l = lambda_runs[:, -500:].mean(1)
    summary_rows.append((
        label,
        last_p.mean(), last_p.std(ddof=1)/np.sqrt(len(SEEDS)),
        last_l.mean(), last_l.std(ddof=1)/np.sqrt(len(SEEDS))
    ))

# ─── SUMMARY TABLE ──────────────────────────────────────────────
print("\n── Last-500-episode average return  (mean ± SEM over 5 seeds) ──")
print(f"{'grid':<10}│{'Plain SARSA':>20}│{'TO-SARSA(λ)':>20}")
print("-"*54)
for lbl, mp, sp, ml, sl in summary_rows:
    print(f"{lbl:<10}│{mp:8.2f} ± {sp:5.2f}│{ml:8.2f} ± {sl:5.2f}")


# In[56]:


"""
CartPole – Plain SARSA  vs  True-online SARSA(λ)
Compare multiple discretisations in one run
"""
import random, numpy as np, gymnasium as gym, matplotlib.pyplot as plt
from cartpole_wrapper import CartpoleWrapper

# ─── GLOBAL HYPERPARAMETERS ───────────────────────────────────────
SEED = 42
np.random.seed(SEED); random.seed(SEED)

GAMMA   = 0.999
ALPHA   = 0.15
EPS0    = 1.0
EPS_MIN = 0.02
EPS_DEC = 0.995
EPISODES= 10_000
MAX_STEPS = 500
LAMBDA = 0.8
MA_WIN = 500

# ─── Choose discretisations to test ──────────────────────────────
# (label , position_bins , velocity_bins , angular_velocity_bins)
DISCRETISATIONS = [
    ("coarse" ,  6,  6, 6),
    ("medium" , 10, 10, 10),
    ("fine"   , 30, 30, 30),
    ("refined", 40, 40, 40)
]

# ─── helpers ──────────────────────────────────────────────────────
def eps_greedy(Qrow, eps):
    return random.randrange(len(Qrow)) if random.random() < eps else int(Qrow.argmax())

def moving_avg(x, w):
    return np.convolve(x, np.ones(w)/w, mode="valid") if len(x) >= w else np.array([])

def make_wrapper(pb, vb, ab):
    env = gym.make("CartPole-v1")
    return CartpoleWrapper(
        env,
        position_bins=pb,
        velocity_bins=vb,
        angular_velocity_bins=ab,
        threshold_bins=env.unwrapped.tau
    )

# ─── Plain SARSA ─────────────────────────────────────────────────
def train_plain_sarsa(wrapped):
    nS, nA = len(wrapped.P), 2
    Q = np.zeros((nS,nA)); returns=[]
    for ep in range(EPISODES):
        eps = max(EPS_MIN, EPS0*(EPS_DEC**ep))
        s,_ = wrapped.reset(); a = eps_greedy(Q[s], eps); G=0
        for _ in range(MAX_STEPS):
            s2,r,term,trunc,_ = wrapped.step(a); G+=r
            a2 = eps_greedy(Q[s2], eps)
            Q[s,a] += ALPHA*(r + GAMMA*Q[s2,a2]*(not(term or trunc)) - Q[s,a])
            s,a = s2,a2
            if term or trunc: break
        returns.append(G)
    return Q, np.array(returns)

# ─── True-online SARSA(λ) (Dutch traces) ─────────────────────────
def train_true_online_lambda(wrapped):
    nS, nA = len(wrapped.P), 2
    Q = np.zeros((nS,nA)); returns=[]
    for ep in range(EPISODES):
        eps = max(EPS_MIN, EPS0*(EPS_DEC**ep))
        E   = np.zeros_like(Q); q_old = 0
        s,_ = wrapped.reset(); a = eps_greedy(Q[s], eps); G=0
        for _ in range(MAX_STEPS):
            s2,r,term,trunc,_ = wrapped.step(a); G+=r
            a2 = eps_greedy(Q[s2], eps)
            q, q_next = Q[s,a], Q[s2,a2]
            delta = r + GAMMA*q_next*(not(term or trunc)) - q

            E[s,a] += 1 - ALPHA*GAMMA*LAMBDA*E[s,a]
            Q      += ALPHA*(delta + q - q_old)*E
            Q[s,a] -= ALPHA*(q - q_old)
            q_old   = q_next
            E      *= GAMMA*LAMBDA

            s,a = s2,a2
            if term or trunc: break
        returns.append(G)
    return Q, np.array(returns)

# ─── MAIN loop over discretisations ──────────────────────────────
summary_rows = []

for label, pb, vb, ab in DISCRETISATIONS:
    print(f"\n=== {label.upper()} grid  (pos={pb}, vel={vb}, ang_vel={ab}) ===")

    wrapped = make_wrapper(pb, vb, ab)

    Qp, R_plain   = train_plain_sarsa(wrapped)
    Qt, R_lambda  = train_true_online_lambda(wrapped)

    # plot
    ma_p , ma_l   = moving_avg(R_plain, MA_WIN), moving_avg(R_lambda, MA_WIN)
    plt.figure(figsize=(9,5))
    plt.plot(ma_p , label="Plain SARSA")
    plt.plot(ma_l , label=f"TO-SARSA(λ={LAMBDA})")
    plt.xlabel("Episode"); plt.ylabel(f"{MA_WIN}-ep MA return")
    plt.title(f"{label} discretisation"); plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    # collect last-500 stats
    last_p = R_plain [-500:].mean()
    last_l = R_lambda[-500:].mean()
    summary_rows.append((label, last_p, last_l))

# ─── SUMMARY TABLE ───────────────────────────────────────────────
print("\n\n── Last-500-episode average return ──")
print(f"{'grid':<10}│{'Plain SARSA':>14}│{'TO-SARSA(λ)':>14}")
print("-"*40)
for lbl, lp, ll in summary_rows:
    print(f"{lbl:<10}│{lp:14.2f}│{ll:14.2f}")


# ## Cartpole DQN

# In[49]:


# Must run this!!
# ─────────────── Cell 1: DQNAgent + Helpers (Double-DQN) ───────────────
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ─── GLOBAL SEED ───────────────────────────
SEED = 42

# ─── REPRODUCIBILITY ───────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)
    def push(self, *transition):
        self.buf.append(tuple(transition))
    def sample(self, batch_size):
        idx = random.sample(range(len(self.buf)), batch_size)
        states, actions, rewards, next_states, dones = zip(*(self.buf[i] for i in idx))
        return (torch.stack(states),
                torch.tensor(actions, dtype=torch.long),
                torch.tensor(rewards, dtype=torch.float32),
                torch.stack(next_states),
                torch.tensor(dones,   dtype=torch.float32))
    def __len__(self):
        return len(self.buf)

class DQNAgent:
    def __init__(self,
                 state_dim,
                 action_dim,
                 hidden=64,
                 lr=1e-3,
                 gamma=0.99,
                 eps_start=1.0,
                 eps_end=0.01,
                 eps_decay=500,     # changed this to a smaller value
                 buffer_size=10000,  # need it to be large
                 batch_size=64):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer  = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.gamma      = gamma
        self.eps_start  = eps_start
        self.eps_end    = eps_end
        self.eps_decay  = eps_decay
        self.batch_size = batch_size

        self.memory     = ReplayBuffer(capacity=buffer_size)
        self.steps_done = 0

    def select_action(self, state, eps=None):
        """
        state:  Tensor of shape (1, state_dim)
        eps:    if provided, use this; otherwise compute from self.steps_done
        """
        if eps is None:
            # exponential decay fallback
            eps = self.eps_end + (self.eps_start - self.eps_end) * \
                  np.exp(-1. * self.steps_done / self.eps_decay)
        self.steps_done += 1

        if random.random() < eps:
            return random.randrange(self.policy_net.net[-1].out_features)
        with torch.no_grad():
            return int(self.policy_net(state).argmax(dim=1).item())

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states      = states.to(self.device)            # (B, state_dim)
        actions     = actions.unsqueeze(1).to(self.device)  # (B,1)
        rewards     = rewards.to(self.device)           # (B,)
        next_states = next_states.to(self.device)       # (B, state_dim)
        dones       = dones.to(self.device)             # (B,)

        # 1) current Q-values
        q_values = self.policy_net(states).gather(1, actions).squeeze()  # (B,)

        # 2) Double-DQN target:
        #    a) use policy_net to pick best next‐action
        best_next = self.policy_net(next_states).argmax(dim=1, keepdim=True)  # (B,1)
        #    b) use target_net to evaluate that action
        next_q    = self.target_net(next_states).gather(1, best_next).squeeze()  # (B,)

        target_q  = rewards + (1 - dones) * self.gamma * next_q

        loss = nn.MSELoss()(q_values, target_q.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


# In[51]:


# ─────────────── Cell 2: Train Double-DQN on CartPole ───────────────
import gymnasium as gym
import torch
import numpy as np

# hyper-params
num_episodes  = 2000
print_every   = 50      # log every N episodes
ma_window     = 100     # moving average window
target_update = 1       # sync target_net every episode

env   = gym.make("CartPole-v1")
env.reset(seed=SEED)
env.action_space.seed(SEED)

agent = DQNAgent(
    state_dim   = env.observation_space.shape[0],
    action_dim  = env.action_space.n,
    hidden      = 128,
    lr          = 1e-4,
    gamma       = 0.99,
    eps_start   = 1.0,
    eps_end     = 0.01,
    eps_decay   = 200,      # faster decay
    buffer_size = 50_000,
    batch_size  = 128
)

episode_returns = []

for ep in range(1, num_episodes+1):
    # 1) compute a steeper exponential ε
    eps = agent.eps_end + (agent.eps_start - agent.eps_end) * np.exp(-5 * ep / num_episodes)

    # 2) reset environment
    obs, _ = env.reset()
    state   = torch.tensor(obs, dtype=torch.float32).to(agent.device)
    total_r = 0.0
    done    = False

    # 3) run one episode
    while not done:
        # pick action with current ε
        action = agent.select_action(state.unsqueeze(0), eps)
        nxt_obs, r, term, trunc, _ = env.step(action)
        done    = term or trunc
        total_r += r

        next_state = torch.tensor(nxt_obs, dtype=torch.float32).to(agent.device)
        agent.memory.push(state, action, r, next_state, done)
        agent.optimize()
        state = next_state

    episode_returns.append(total_r)

    # 4) sync target network
    if ep % target_update == 0:
        agent.update_target()

    # 5) compute moving average
    if len(episode_returns) >= ma_window:
        ma = np.mean(episode_returns[-ma_window:])
    else:
        ma = np.mean(episode_returns)

    # 6) logging
    if ep == 1 or ep % print_every == 0:
        print(f"Episode {ep:>4}/{num_episodes} │ "
              f"R={total_r:>4.0f} │ "
              f"{ma_window}-ep MA={ma:>5.1f} │ ε={eps:.2f}")

env.close()


# In[80]:


# Cell 3 — Plot DQN Learning Curve (100-ep MA + log markers)
import matplotlib.pyplot as plt
import numpy as np

returns = np.array(episode_returns)
N       = len(returns)

# (a) raw returns as a very light curve
eps = np.arange(1, N+1)
plt.figure(figsize=(10,4))
plt.plot(eps, returns, alpha=0.1, label="Return per Episode")

# (b) 100-episode moving average
window = 100
ma = np.convolve(returns, np.ones(window)/window, mode='valid')
# x-values for MA end at window..N
plt.plot(np.arange(window, N+1), ma, color="C0", lw=2, label=f"{window}-ep MA")

# (c) overlay the print‐out points every 50 episodes
log_eps = np.arange(window, N+1, 50)      # only after we have >= window
log_ma  = ma[::50]                        # these are the MA values at those eps
plt.scatter(log_eps, log_ma, c="C1", s=50, label="Logged @50-ep", zorder=4)

plt.xlabel("Episode")
plt.ylabel("Return")
plt.title("DQN on CartPole-v1 Learning Curve")
plt.legend()
plt.tight_layout()
plt.show()


# In[160]:


# Cell 3′ — Smoothed DQN Learning Curve
import matplotlib.pyplot as plt
import numpy as np

# assume episode_returns is your list of floats from Cell 2
returns = np.array(episode_returns)
N = len(returns)
eps = np.arange(1, N+1)

# 1) long-window moving average
win = 50
ma = np.convolve(returns, np.ones(win)/win, mode='valid')
ma_x = np.arange(win, N+1)

# 2) exponential moving average
alpha = 0.05
ema = np.empty_like(returns)
ema[0] = returns[0]
for t in range(1, N):
    ema[t] = alpha * returns[t] + (1-alpha) * ema[t-1]

# 3) best‐so‐far (cumulative max)
best = np.maximum.accumulate(returns)

plt.figure(figsize=(10,5))
plt.plot(eps, returns, alpha=0.2, label="raw return")
plt.plot(ma_x, ma,       lw=2, label=f"{win}-ep MA")
plt.plot(eps, ema,       lw=2, label=f"EMA (α={alpha})")
plt.plot(eps, best,      lw=2, label="best so far")

plt.xlabel("Episode")
plt.ylabel("Return")
plt.title("DQN on CartPole-v1 (Smoothed)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# In[4]:


# No slow or fast schedules
# 128^2

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd
from cartpole_wrapper import CartpoleWrapper

# ─── GLOBAL SEED ───────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# 1) Q-network, replay buffer, agent
# ──────────────────────────────────────────────────────────────────────────────
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden,    hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity):  self.buf = deque(maxlen=capacity)
    def push(self, *t):            self.buf.append(tuple(t))
    def sample(self, batch_size):
        idx = random.sample(range(len(self.buf)), batch_size)
        S,A,R,NS,D = zip(*(self.buf[i] for i in idx))
        return (torch.stack(S),
                torch.tensor(A, dtype=torch.long),
                torch.tensor(R, dtype=torch.float32),
                torch.stack(NS),
                torch.tensor(D, dtype=torch.float32))
    def __len__(self): return len(self.buf)

class DQNAgent:
    def __init__(self, state_dim, action_dim,
                 hidden=128, lr=1e-4, gamma=0.99,
                 eps_start=1.0, eps_end=0.01, eps_decay=200,
                 buffer_size=50_000, batch_size=128):
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer  = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.gamma, self.eps_start, self.eps_end, self.eps_decay = (
            gamma, eps_start, eps_end, eps_decay
        )
        self.memory     = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.steps      = 0

    def select_action(self, state, eps=None):
        if eps is None:
            eps = self.eps_end + (self.eps_start - self.eps_end) * \
                  np.exp(-1. * self.steps / self.eps_decay)
        self.steps += 1

        if random.random() < eps:
            return random.randrange(self.policy_net.net[-1].out_features)
        with torch.no_grad():
            return int(self.policy_net(state).argmax(dim=1).item())

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return None
        S,A,R,NS,D = self.memory.sample(self.batch_size)
        S,NS = S.to(self.device), NS.to(self.device)
        A     = A.unsqueeze(1).to(self.device)
        R,D   = R.to(self.device), D.to(self.device)

        q_vals = self.policy_net(S).gather(1, A).squeeze()
        best_n = self.policy_net(NS).argmax(dim=1, keepdim=True)
        next_q = self.target_net(NS).gather(1, best_n).squeeze()
        target = R + (1 - D) * self.gamma * next_q

        loss = nn.MSELoss()(q_vals, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# ──────────────────────────────────────────────────────────────────────────────
# 2) Single‐seed training function
# ──────────────────────────────────────────────────────────────────────────────
def train_dqn(seed, num_episodes=2000, print_every=50, ma_window=100):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    agent = DQNAgent(
        state_dim  = env.observation_space.shape[0],
        action_dim = env.action_space.n,
    )

    returns, losses = [], []
    for ep in range(1, num_episodes+1):
        obs, _ = env.reset()
        state  = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
        total_r, done = 0.0, False

        while not done:
            eps    = agent.eps_end + (agent.eps_start-agent.eps_end)*np.exp(-5*ep/num_episodes)
            action = agent.select_action(state, eps)
            nxt_obs, r, term, trunc, _ = env.step(action)
            done   = term or trunc
            total_r += r

            next_state = torch.tensor(nxt_obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            agent.memory.push(state.squeeze(0), action, r, next_state.squeeze(0), done)
            l = agent.optimize()
            if l is not None: losses.append(l)

            state = next_state

        returns.append(total_r)
        if ep==1 or ep%print_every==0:
            ma = np.mean(returns[-ma_window:])
            print(f"Episode {ep:4d}/{num_episodes} │ R={total_r:4.0f} │ MA{ma_window}={ma:5.1f} │ ε={eps:.2f}")
        agent.update_target()

    env.close()
    return np.array(returns), np.array(losses)

# ──────────────────────────────────────────────────────────────────────────────
# 3) Multi‐seed experiment + plot mean±std of returns
# ──────────────────────────────────────────────────────────────────────────────
SEEDS = [0,1,2,3,4]
all_returns = [train_dqn(s)[0] for s in SEEDS]
all_returns = np.stack(all_returns)

mean_R = all_returns.mean(axis=0)
std_R  = all_returns.std(axis=0)

plt.figure(figsize=(10,4))
eps = np.arange(1, len(mean_R)+1)
plt.plot(eps, mean_R, label="Mean return")
plt.fill_between(eps, mean_R-std_R, mean_R+std_R, alpha=0.2, label="±1 std")
plt.xlabel("Episode"); plt.ylabel("Return")
plt.title("DQN average over 5 seeds"); plt.legend(); plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 4) Plot loss curve (seed=0)
# ──────────────────────────────────────────────────────────────────────────────
_, losses = train_dqn(seed=0)
plt.figure(figsize=(8,4))
plt.plot(losses, lw=1)
plt.xlabel("Gradient step"); plt.ylabel("MSE loss")
plt.title("Training loss (seed 0)"); plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 6) Hyperparameter summary table
# ──────────────────────────────────────────────────────────────────────────────
hp = {
    "hidden_units": [128],
    "lr":           [1e-4],
    "gamma":        [0.99],
    "eps_decay":    [200],
    "buffer_size":  [50_000],
    "batch_size":   [128]
}
df_hp = pd.DataFrame(hp)
print("\n# DQN hyperparameters")
print(df_hp.to_markdown(index=False))


# In[97]:


# exp decay visitation

import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
from cartpole_wrapper import CartpoleWrapper

# ─── GLOBAL SETTINGS ───────────────────────────
SEED = 42
NUM_EPISODES = 2000
MAX_STEPS = 500
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995

# ─── EXPONENTIAL EPSILON DECAY FUNCTION ───────
def exponential_epsilon(ep, eps_start=1.0, eps_end=0.01, eps_decay=0.995):
    return max(eps_end, eps_start * (eps_decay ** ep))

# ─── TRAIN AND COUNT VISITATIONS ───────────────
def train_dqn_exp_visits():
    env = gym.make("CartPole-v1")
    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    wrapper = CartpoleWrapper(
        env,
        position_bins=6,
        velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=env.unwrapped.tau
    )

    nS = len(wrapper.P)
    visit_counts = np.zeros(nS, dtype=int)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    agent = DQNAgent(state_dim=env.observation_space.shape[0],
                     action_dim=env.action_space.n)

    for ep in range(1, NUM_EPISODES + 1):
        obs, _ = env.reset(seed=SEED + ep)
        done = False

        eps = exponential_epsilon(ep, EPSILON_START, EPSILON_END, EPSILON_DECAY)

        for _ in range(MAX_STEPS):
            s_disc = wrapper.transform_obs(obs)
            visit_counts[s_disc] += 1

            state_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            action = agent.select_action(state_tensor, eps=eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.memory.push(
                torch.tensor(obs, dtype=torch.float32),
                action,
                reward,
                torch.tensor(next_obs, dtype=torch.float32),
                done
            )
            agent.optimize()
            obs = next_obs

            if done:
                break

        agent.update_target()

    env.close()
    return visit_counts, wrapper

# ─── RUN AND PLOT VISITATION HEATMAP ───────────
visit_counts, wrapper = train_dqn_exp_visits()

# Extract discretizer info
wrapper_disc = next(
    c.cell_contents for c in wrapper.transform_obs.__closure__
    if hasattr(c.cell_contents, "position_bins")
)

shape4 = (
    wrapper_disc.position_bins,
    wrapper_disc.velocity_bins,
    len(wrapper_disc.angle_bins),
    wrapper_disc.angular_velocity_bins
)

vis4 = visit_counts.reshape(shape4)
vis2 = vis4.sum(axis=(1, 3))  # sum out velocity and angular velocity

plt.figure(figsize=(6, 5))
plt.imshow(vis2.T, origin="lower", aspect="auto")
plt.colorbar(label="visit count")
plt.xlabel("Position bin")
plt.ylabel("Angle bin")
plt.title("DQN visitation map with exponential epsilon decay")
plt.tight_layout()
plt.show()


# In[91]:


# linear decay visitation

import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
from cartpole_wrapper import CartpoleWrapper

# ─── GLOBAL SETTINGS ───────────────────────────
SEED = 42
NUM_EPISODES = 2000
MAX_STEPS = 500

# ─── LINEAR EPSILON DECAY FUNCTION ─────────────
def linear_epsilon(ep, total_eps, eps_start=1.0, eps_end=0.01):
    return max(eps_end, eps_start - (eps_start - eps_end) * (ep / total_eps))

# ─── TRAIN AND COUNT VISITATIONS ───────────────
def train_dqn_linear_visits():
    env = gym.make("CartPole-v1")
    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    wrapper = CartpoleWrapper(
        env,
        position_bins=6,
        velocity_bins=6,
        angular_velocity_bins=12,
        threshold_bins=env.unwrapped.tau
    )

    nS = len(wrapper.P)
    visit_counts = np.zeros(nS, dtype=int)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    agent = DQNAgent(state_dim=env.observation_space.shape[0],
                     action_dim=env.action_space.n)

    for ep in range(1, NUM_EPISODES + 1):
        obs, _ = env.reset(seed=SEED + ep)
        done = False

        eps = linear_epsilon(ep, NUM_EPISODES)

        for _ in range(MAX_STEPS):
            s_disc = wrapper.transform_obs(obs)
            visit_counts[s_disc] += 1

            state_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            action = agent.select_action(state_tensor, eps=eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.memory.push(
                torch.tensor(obs, dtype=torch.float32),
                action,
                reward,
                torch.tensor(next_obs, dtype=torch.float32),
                done
            )
            agent.optimize()
            obs = next_obs

            if done:
                break

        agent.update_target()

    env.close()
    return visit_counts, wrapper

# ─── RUN AND PLOT VISITATION HEATMAP ───────────
visit_counts, wrapper = train_dqn_linear_visits()

# Extract discretizer info
wrapper_disc = next(
    c.cell_contents for c in wrapper.transform_obs.__closure__
    if hasattr(c.cell_contents, "position_bins")
)

shape4 = (
    wrapper_disc.position_bins,
    wrapper_disc.velocity_bins,
    len(wrapper_disc.angle_bins),
    wrapper_disc.angular_velocity_bins
)

vis4 = visit_counts.reshape(shape4)
vis2 = vis4.sum(axis=(1, 3))  # sum out velocity and angular velocity

plt.figure(figsize=(6, 5))
plt.imshow(vis2.T, origin="lower", aspect="auto")
plt.colorbar(label="visit count")
plt.xlabel("Position bin")
plt.ylabel("Angle bin")
plt.title("DQN visitation map with linear epsilon decay")
plt.tight_layout()
plt.show()


# In[79]:


# No slow or fast schedules

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt
import pandas as pd
from cartpole_wrapper import CartpoleWrapper

# ─── GLOBAL SEED ───────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# 1) Q-network, replay buffer, agent
# ──────────────────────────────────────────────────────────────────────────────
class LightQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64), nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity):  self.buf = deque(maxlen=capacity)
    def push(self, *t):            self.buf.append(tuple(t))
    def sample(self, batch_size):
        idx = random.sample(range(len(self.buf)), batch_size)
        S,A,R,NS,D = zip(*(self.buf[i] for i in idx))
        return (torch.stack(S),
                torch.tensor(A, dtype=torch.long),
                torch.tensor(R, dtype=torch.float32),
                torch.stack(NS),
                torch.tensor(D, dtype=torch.float32))
    def __len__(self): return len(self.buf)

class DQNAgent:
    def __init__(self, state_dim, action_dim,
                 hidden=128, lr=1e-4, gamma=0.99,
                 eps_start=1.0, eps_end=0.01, eps_decay=200,
                 buffer_size=50_000, batch_size=128):
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = LightQNetwork(state_dim, action_dim).to(self.device)
        self.target_net = LightQNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer  = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.gamma, self.eps_start, self.eps_end, self.eps_decay = (
            gamma, eps_start, eps_end, eps_decay
        )
        self.memory     = ReplayBuffer(buffer_size)
        self.batch_size = batch_size
        self.steps      = 0

    def select_action(self, state, eps=None):
        if eps is None:
            eps = self.eps_end + (self.eps_start - self.eps_end) * \
                  np.exp(-1. * self.steps / self.eps_decay)
        self.steps += 1

        if random.random() < eps:
            return random.randrange(self.policy_net.net[-1].out_features)
        with torch.no_grad():
            return int(self.policy_net(state).argmax(dim=1).item())

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return None
        S,A,R,NS,D = self.memory.sample(self.batch_size)
        S,NS = S.to(self.device), NS.to(self.device)
        A     = A.unsqueeze(1).to(self.device)
        R,D   = R.to(self.device), D.to(self.device)

        q_vals = self.policy_net(S).gather(1, A).squeeze()
        best_n = self.policy_net(NS).argmax(dim=1, keepdim=True)
        next_q = self.target_net(NS).gather(1, best_n).squeeze()
        target = R + (1 - D) * self.gamma * next_q

        loss = nn.MSELoss()(q_vals, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# ──────────────────────────────────────────────────────────────────────────────
# 2) Single‐seed training function
# ──────────────────────────────────────────────────────────────────────────────
def train_dqn(seed, num_episodes=2000, print_every=50, ma_window=100):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    agent = DQNAgent(
        state_dim  = env.observation_space.shape[0],
        action_dim = env.action_space.n,
    )

    returns, losses = [], []
    for ep in range(1, num_episodes+1):
        obs, _ = env.reset()
        state  = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
        total_r, done = 0.0, False

        while not done:
            eps    = agent.eps_end + (agent.eps_start-agent.eps_end)*np.exp(-5*ep/num_episodes)
            action = agent.select_action(state, eps)
            nxt_obs, r, term, trunc, _ = env.step(action)
            done   = term or trunc
            total_r += r

            next_state = torch.tensor(nxt_obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            agent.memory.push(state.squeeze(0), action, r, next_state.squeeze(0), done)
            l = agent.optimize()
            if l is not None: losses.append(l)

            state = next_state

        returns.append(total_r)
        if ep==1 or ep%print_every==0:
            ma = np.mean(returns[-ma_window:])
            print(f"Episode {ep:4d}/{num_episodes} │ R={total_r:4.0f} │ MA{ma_window}={ma:5.1f} │ ε={eps:.2f}")
        agent.update_target()

    env.close()
    return np.array(returns), np.array(losses)

# ──────────────────────────────────────────────────────────────────────────────
# 3) Multi‐seed experiment + plot mean±std of returns
# ──────────────────────────────────────────────────────────────────────────────
SEEDS = [0,1,2,3,4]
all_returns = [train_dqn(s)[0] for s in SEEDS]
all_returns = np.stack(all_returns)

mean_R = all_returns.mean(axis=0)
std_R  = all_returns.std(axis=0)

plt.figure(figsize=(10,4))
eps = np.arange(1, len(mean_R)+1)
plt.plot(eps, mean_R, label="Mean return")
plt.fill_between(eps, mean_R-std_R, mean_R+std_R, alpha=0.2, label="±1 std")
plt.xlabel("Episode"); plt.ylabel("Return")
plt.title("DQN average over 5 seeds"); plt.legend(); plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 4) Plot loss curve (seed=0)
# ──────────────────────────────────────────────────────────────────────────────
_, losses = train_dqn(seed=0)
plt.figure(figsize=(8,4))
plt.plot(losses, lw=1)
plt.xlabel("Gradient step"); plt.ylabel("MSE loss")
plt.title("Training loss (seed 0)"); plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 5) State‐visitation heatmap via wrapper.transform_obs
# ──────────────────────────────────────────────────────────────────────────────
# build raw env0 + wrapper (reuse SEED for consistency)
env0 = gym.make("CartPole-v1")
env0.reset(seed=SEED); env0.action_space.seed(SEED)
wrapper = CartpoleWrapper(
    env0,
    position_bins=6, velocity_bins=6,
    angular_velocity_bins=12,
    threshold_bins=env0.unwrapped.tau
)

agent = DQNAgent(4, 2)   # random weights are fine for the smoke test
nS = len(wrapper.P)
visit_counts = np.zeros(nS, dtype=int)

# short greedy rollout (50 steps)
cont_obs, _ = env0.reset(seed=SEED)
for _ in range(50):
    s = wrapper.transform_obs(cont_obs)
    visit_counts[s] += 1

    x = torch.tensor(cont_obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        a = int(agent.policy_net(x).argmax(dim=1))

    cont_obs, r, term, trunc, _ = env0.step(a)
    if term or trunc:
        break

# ─ reshape & plot ────────────────────────────────────────────────────────────
# pull the discretizer itself out of the transform_obs closure:
disc = next(
    c.cell_contents
    for c in wrapper.transform_obs.__closure__
    if hasattr(c.cell_contents, "position_bins")
)

shape4 = (
    disc.position_bins,
    disc.velocity_bins,
    len(disc.angle_bins),          # your adaptive angle bins
    disc.angular_velocity_bins
)
vis4 = visit_counts.reshape(shape4)
vis2 = vis4.sum(axis=(1,3))

plt.figure(figsize=(6,5))
plt.imshow(vis2.T, origin="lower", aspect="auto")
plt.colorbar(label="visit count")
plt.xlabel("position bin"); plt.ylabel("angle bin")
plt.title("State visitation heatmap")
plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# 6) Hyperparameter summary table
# ──────────────────────────────────────────────────────────────────────────────
hp = {
    "hidden_units": [128],
    "lr":           [1e-4],
    "gamma":        [0.99],
    "eps_decay":    [200],
    "buffer_size":  [50_000],
    "batch_size":   [128]
}
df_hp = pd.DataFrame(hp)
print("\n# DQN hyperparameters")
print(df_hp.to_markdown(index=False))


# In[8]:


# save data from above
np.savez("dqn_baseline_seed_0-4.npz",
         returns=all_returns,
         mean_R=mean_R, std_R=std_R,
         policy_net=agent.policy_net.state_dict())


# In[57]:


import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym

from cartpole_wrapper import CartpoleWrapper
from your_dqn_module import DQNAgent   # wherever you keep DQNAgent

# ─────────────── global hyperparams ──────────────────────────
SEED      = 42
NUM_EPS   = 2000
MAX_STEPS = 500
DECAYS    = [("slow-decay", 1), ("fast-decay", 5)]

# ─────────────── patched train_dqn ──────────────────────────
def train_dqn_with_visits(k_exp):
    env = gym.make("CartPole-v1")
    tau = env.unwrapped.tau
    wrapper = CartpoleWrapper(env,
                              position_bins=6,
                              velocity_bins=6,
                              angular_velocity_bins=12,
                              threshold_bins=tau)
    nS = len(wrapper.P)
    visits = np.zeros(nS, int)

    # seed everything
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    agent = DQNAgent(state_dim=env.observation_space.shape[0],
                     action_dim=env.action_space.n)

    returns = []

    for ep in range(1, NUM_EPS+1):
        obs, _ = env.reset(seed=SEED+ep)
        total_r, done = 0.0, False

        # compute ε once per episode
        eps = max(agent.eps_end,
                  agent.eps_end + (agent.eps_start - agent.eps_end)
                  * np.exp(-k_exp * ep / NUM_EPS))

        for t in range(MAX_STEPS):
            # *** count the *current* state before stepping ***
            s_disc = wrapper.transform_obs(obs)
            visits[s_disc] += 1

            # pick action & step
            a = agent.select_action(
                torch.tensor(obs, dtype=torch.float32)
                     .unsqueeze(0).to(agent.device),
                eps=eps
            )
            nxt_obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            total_r += r

            # store & learn
            agent.memory.push(
                torch.tensor(obs, dtype=torch.float32),
                a, r,
                torch.tensor(nxt_obs, dtype=torch.float32),
                done
            )
            agent.optimize()

            obs = nxt_obs
            if done:
                break

        agent.update_target()
        returns.append(total_r)

    env.close()
    return np.array(returns), visits, wrapper

# ─────────────── run both decays ─────────────────────────────
results = {}
vis_maps = {}
for label, k in DECAYS:
    R, visits, wrapper = train_dqn_with_visits(k)
    results[label] = R
    vis_maps[label] = (visits, wrapper)

# ─────────────── plot learning curves ────────────────────────
plt.figure(figsize=(10,4))
for lbl, R in results.items():
    plt.plot(R, label=lbl, lw=1.5)
plt.xlabel("Episode")
plt.ylabel("Return")
plt.title("DQN returns under two ε-decay schedules")
plt.legend()
plt.grid(True, ls=":")
plt.tight_layout()
plt.show()

# ─────────────── plot training‐time heatmaps ─────────────────
plt.figure(figsize=(12,5))
for i, (lbl, (visits, wrapper)) in enumerate(vis_maps.items(), 1):
    # reshape into (pos, vel, ang, angvel) then sum out vel & angvel
    disc = next(c.cell_contents
                for c in wrapper.transform_obs.__closure__
                if hasattr(c.cell_contents, "position_bins"))
    shape4 = (
        disc.position_bins,
        disc.velocity_bins,
        len(disc.angle_bins),
        disc.angular_velocity_bins
    )
    heat = visits.reshape(shape4).sum(axis=(1,3))

    ax = plt.subplot(1, 2, i)
    sns.heatmap(
        np.flipud(heat.T),
        cmap="viridis",
        cbar=(i==2),
        cbar_kws={"label": "visit count"}
    )
    ax.set_title(f"{lbl} (visits over {NUM_EPS} eps.)")
    ax.set_xlabel("Position bin")
    ax.set_ylabel("Angle bin")

plt.suptitle("State-visitation during training", y=1.03)
plt.tight_layout()
plt.show()


# # Smoke test for visitation

# In[227]:


import gymnasium as gym
import numpy as np
import torch
import random
from cartpole_wrapper import CartpoleWrapper

# ── (Re-run your QNetwork, ReplayBuffer, DQNAgent here) ──

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Build env + wrapper
env0 = gym.make("CartPole-v1")
wrapper = CartpoleWrapper(
    env0,
    position_bins=6, velocity_bins=6,
    angular_velocity_bins=12,
    threshold_bins=env0.unwrapped.tau
)

# Smoke-test reset→transform
s_wrapped, _ = wrapper.reset(seed=SEED)
cont_obs, _ = env0.reset(seed=SEED)
assert wrapper.transform_obs(cont_obs) == s_wrapped

# Short greedy rollout
agent = DQNAgent(4, 2)  # fresh agent
nS = len(wrapper.P)
visits = np.zeros(nS, int)
cont_obs, _ = env0.reset(seed=SEED)
for _ in range(50):
    s = wrapper.transform_obs(cont_obs)
    visits[s] += 1
    x = torch.tensor(cont_obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        a = int(agent.policy_net(x).argmax(1))
    cont_obs, _, term, trunc, _ = env0.step(a)
    if term or trunc:
        break

print("First 10 visit counts:", visits[:10])
print("Nonzero bins after 50 steps:", np.count_nonzero(visits), "/", nS)


# In[232]:


import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn, torch.optim as optim
from cartpole_wrapper import CartpoleWrapper

# ── your QNetwork, ReplayBuffer, DQNAgent definitions here ──
# (exactly as before)

# 0) reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# 1) build the raw gym env and the discretizing wrapper
env0 = gym.make("CartPole-v1")
wrapper = CartpoleWrapper(
    env0,
    position_bins=6,
    velocity_bins=6,
    angular_velocity_bins=12,
    threshold_bins=env0.unwrapped.tau
)

# 2) smoke‐test reset→transform
s_wrapped, info_wrapped = wrapper.reset(seed=SEED)
assert isinstance(s_wrapped, (int, np.integer)), f"got discrete state: {type(s_wrapped)}"
assert isinstance(info_wrapped, dict)

cont_obs, info0 = env0.reset(seed=SEED)
assert isinstance(cont_obs, np.ndarray) and cont_obs.shape == env0.observation_space.shape

# this must agree
s2 = wrapper.transform_obs(cont_obs)
assert s2 == s_wrapped, f"reset→{s_wrapped} vs transform→{s2}"
print("✅ reset + transform signatures are correct")

# 3) one short greedy rollout (50 steps) using env0 + wrapper.transform_obs
agent = DQNAgent(
    state_dim=4, action_dim=2,
    hidden=128, lr=1e-4, gamma=0.99,
    eps_start=1.0, eps_end=0.01, eps_decay=200,
    buffer_size=50_000, batch_size=128
)

nS = len(wrapper.P)
visit_counts = np.zeros(nS, dtype=int)

cont_obs, _ = env0.reset(seed=SEED)
for _ in range(50):
    # discretize the *continuous* obs
    s = wrapper.transform_obs(cont_obs)
    visit_counts[s] += 1

    # pick greedy action on the continuous obs
    x = torch.tensor(cont_obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        a = int(agent.policy_net(x).argmax(dim=1))

    # step the raw env, get next continuous obs
    cont_obs, r, term, trunc, _ = env0.step(a)
    if term or trunc:
        break

print("First 10 visit counts:", visit_counts[:10])
print("Nonzero bins after 50 steps:", np.count_nonzero(visit_counts), "/", nS)
print("✅ full smoke-test passed — no more `obs` or indexing errors!")


# In[ ]:




