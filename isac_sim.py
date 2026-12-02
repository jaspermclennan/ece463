"""
ISAC "person-down" detection with random ON/OFF sensing towers.
ECE 463 poster project - Part 3 (analytic model) + Part 4 (simulation).

Model (slotted-ALOHA style):
  - Time is divided into slots of length TAU.
  - In each slot, each of the N towers turns sensing ON with probability a.
  - Exactly 1 tower ON  -> it detects the victim with probability PD.
    0 towers ON         -> nobody looked (idle slot).
    2+ towers ON        -> interference, slot wasted (collision).
  - After detection, the alert takes D seconds to reach emergency services.

Analytic results (Binomial + Geometric distributions):
  q            = N * a * (1-a)^(N-1) * PD       (per-slot success probability)
  mean latency = TAU / q + D
  P(<= 1 s)    = 1 - (1-q)^K,  K = floor((DEADLINE - D) / TAU)
  best a       = 1/N                            (slotted ALOHA optimum)

Scenarios simulated:
  A - exactly the model's assumptions (independent coin flips each slot)
  B - "sticky" ON/OFF: each tower is a 2-state Markov chain with the same
      average ON fraction a, but stays ON ~3 slots at a time.

Run:  python3 isac_sim.py      (needs numpy + matplotlib)
Outputs go to ./out/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from matplotlib.patches import FancyArrowPatch, Circle

# ---------------- Parameters ----------------
TAU = 0.100          # slot length (s)
D = 0.020            # alert reporting delay (s)
PD = 0.9             # per-attempt detection probability
DEADLINE = 1.0       # 3GPP TS 22.137-style latency target (s)
TARGET = 0.99        # 1% missed detection -> 99% within deadline
N_LIST = [2, 4, 8]
A_SWEEP = np.round(np.linspace(0.02, 0.70, 35), 3)
TRIALS = 10_000
STICKY_ON_LEN = 3    # Scenario B: mean ON burst length (slots)
MAX_SLOTS = 20_000   # safety cap per trial
SEED = 463

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)

# Poster styling: big fonts, colorblind-safe hues + distinct markers
COLORS = {2: "#257de0", 4: "#f47230", 8: "#00b894"}
MARKERS = {2: "o", 4: "s", 8: "^"}
plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 19, "axes.labelsize": 17,
    "legend.fontsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.8,
    "lines.linewidth": 2.2, "figure.dpi": 100,
})



def plain_log_axis(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

# ---------------- Analytic model ----------------
def q_success(a, N, pd=PD):
    return N * a * (1 - a) ** (N - 1) * pd


def analytic_mean_latency(a, N, pd=PD):
    return TAU / q_success(a, N, pd) + D


def analytic_reliability(a, N, pd=PD):
    K = int(np.floor((DEADLINE - D) / TAU + 1e-9))
    return 1 - (1 - q_success(a, N, pd)) ** K


# ---------------- Simulation ----------------
def simulate(a, N, scenario="A", trials=TRIALS, pd=PD):
    """Slot-by-slot Monte Carlo. Returns (latencies[s], energy_per_tower)."""
    if scenario == "B":
        beta = 1.0 / STICKY_ON_LEN              # P(ON -> OFF)
        alpha = a * beta / (1 - a)              # P(OFF -> ON), keeps pi_ON = a
        state = rng.random((trials, N)) < a     # start in steady state
    slots = np.zeros(trials, dtype=int)
    on_count = np.zeros(trials)
    active = np.ones(trials, dtype=bool)
    t = 0
    while active.any() and t < MAX_SLOTS:
        t += 1
        idx = np.flatnonzero(active)
        if scenario == "A":
            on = rng.random((idx.size, N)) < a
        else:
            s = state[idx]
            u = rng.random(s.shape)
            on = np.where(s, u >= beta, u < alpha)   # Markov step
            state[idx] = on
        k = on.sum(axis=1)
        on_count[idx] += k
        success = (k == 1) & (rng.random(idx.size) < pd)
        done = idx[success]
        slots[done] = t
        active[done] = False
    slots[active] = MAX_SLOTS
    latency = slots * TAU + D
    energy = on_count / (N * slots)
    return latency, energy.mean()


# ---------------- Run everything ----------------
rows = []
results = {}
for scen in ["A", "B"]:
    for N in N_LIST:
        for a in A_SWEEP:
            lat, en = simulate(a, N, scen)
            results[(scen, N, a)] = dict(
                mean=lat.mean(), rel=(lat <= DEADLINE + 1e-9).mean(), energy=en)
            rows.append((scen, N, a, lat.mean(), (lat <= DEADLINE + 1e-9).mean(),
                         en, analytic_mean_latency(a, N), analytic_reliability(a, N)))

with open(os.path.join(OUT, "results.csv"), "w") as f:
    f.write("scenario,N,a,sim_mean_latency_s,sim_P_within_1s,sim_energy_per_tower,"
            "analytic_mean_latency_s,analytic_P_within_1s\n")
    for r in rows:
        f.write(",".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")

a_fine = np.linspace(0.01, 0.72, 400)


def sim_series(scen, N, key):
    return np.array([results[(scen, N, a)][key] for a in A_SWEEP])


# ---- Plot 1: mean latency vs a (headline) ----
fig, ax = plt.subplots(figsize=(10, 7.5))
for N in N_LIST:
    ax.plot(a_fine, analytic_mean_latency(a_fine, N), color=COLORS[N],
            label=f"N = {N} (model)")
    ax.plot(A_SWEEP, sim_series("A", N, "mean"), MARKERS[N], color=COLORS[N],
            ms=8, mec="white", mew=1.2, label=f"N = {N} (simulation)")
    ax.plot(1 / N, analytic_mean_latency(1 / N, N), "*", color="#222222", ms=16, zorder=5)
ax.plot([], [], "*", color="#222222", ms=14, label="optimum a = 1/N")
ax.set_yscale("log")
ax.set_xlabel("Sensing probability per slot, a")
ax.set_ylabel("Mean alert latency (s)")
ax.set_title("Mean alert latency vs. sensing probability (N = 2, 4, 8 towers)")
ax.set_xlim(0, 0.72)
plain_log_axis(ax)
ax.set_ylim(0.15, 100)
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15),
          fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "plot1_latency_vs_a.png"), dpi=200)
plt.close(fig)

# ---- Plot 2: reliability vs a ----
fig, ax = plt.subplots(figsize=(10, 7.5))
for N in N_LIST:
    ax.plot(a_fine, 100 * analytic_reliability(a_fine, N), color=COLORS[N],
            label=f"N = {N} (model)")
    ax.plot(A_SWEEP, 100 * sim_series("A", N, "rel"), MARKERS[N], color=COLORS[N],
            ms=8, mec="white", mew=1.2, label=f"N = {N} (simulation)")
    ax.plot(1 / N, 100 * analytic_reliability(1 / N, N), "*", color="#222222", ms=16, zorder=5)
ax.plot([], [], "*", color="#222222", ms=14, label="optimum a = 1/N")
ax.axhline(100 * TARGET, color="#222222", ls="--", lw=1.8)
ax.text(0.01, 100 * TARGET + 1.5, "3GPP target: 99% within 1 s",
        ha="left", va="bottom", fontsize=14, color="#222222")
ax.set_xlabel("Sensing probability per slot, a")
ax.set_ylabel("Victims reported within 1 s (%)")
ax.set_title("Share of victims reported within 1 s vs. sensing probability")
ax.set_xlim(0, 0.72)
ax.set_ylim(0, 108)
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15),
          fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "plot2_reliability_vs_a.png"), dpi=200)
plt.close(fig)

# ---- Plot 3: model vs sticky Markov ON/OFF (N = 4) ----
N = 4
fig, ax = plt.subplots(figsize=(10, 7.5))
simA = sim_series("A", N, "mean")
simB = sim_series("B", N, "mean")
ax.plot(a_fine, analytic_mean_latency(a_fine, N), color="#555555",
        label="Model (independent slots)")
ax.plot(A_SWEEP, simA, "o", color="#257de0", ms=8, mec="white", mew=1.2,
        label="Sim A: independent ON/OFF")
ax.plot(A_SWEEP, simB, "s", color="#f47230", ms=8, mec="white", mew=1.2,
        label=f"Sim B: sticky Markov ON/OFF (~{STICKY_ON_LEN} slots)")
for series in (simA, simB):
    i = int(np.argmin(series))
    ax.plot(A_SWEEP[i], series[i], "*", color="#222222", ms=16, zorder=5)
ax.plot([], [], "*", color="#222222", ms=14, label="fastest setting (each scenario)")
ax.set_yscale("log")
ax.set_xlabel("Sensing probability per slot, a")
ax.set_ylabel("Mean alert latency (s)")
plain_log_axis(ax)
ax.set_title("Mean alert latency, N = 4: independent (A) vs. sticky (B) ON/OFF")
ax.set_xlim(0, 0.72)
ax.set_ylim(0.2, 5)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15),
          fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "plot3_model_vs_sticky.png"), dpi=200)
plt.close(fig)

# ---- Figure: ON/OFF Markov chain for one tower ----
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.set_xlim(-1.2, 11.2); ax.set_ylim(0, 5); ax.axis("off"); ax.set_aspect("equal")
for (x, lbl, col) in [(2.5, "OFF\n(asleep)", "#9dc8f7"), (7.5, "ON\n(sensing)", "#f9b48c")]:
    ax.add_patch(Circle((x, 2.5), 1.1, fc=col, ec="#222222", lw=2))
    ax.text(x, 2.5, lbl, ha="center", va="center", fontsize=17, weight="bold")
ax.add_patch(FancyArrowPatch((3.5, 3.1), (6.5, 3.1), connectionstyle="arc3,rad=-0.35",
                             arrowstyle="-|>", mutation_scale=22, lw=2))
ax.add_patch(FancyArrowPatch((6.5, 1.9), (3.5, 1.9), connectionstyle="arc3,rad=-0.35",
                             arrowstyle="-|>", mutation_scale=22, lw=2))
ax.text(5, 4.25, "α   (Scenario A: α = a)", ha="center", fontsize=16)
ax.text(5, 0.55, "β   (Scenario A: β = 1 − a;  B: β = 1/3)", ha="center", fontsize=16)
ax.add_patch(FancyArrowPatch((1.6, 3.3), (1.6, 1.7), connectionstyle="arc3,rad=1.6",
                             arrowstyle="-|>", mutation_scale=18, lw=1.8))
ax.text(-0.6, 2.5, "1 − α", ha="center", va="center", fontsize=15)
ax.add_patch(FancyArrowPatch((8.4, 1.7), (8.4, 3.3), connectionstyle="arc3,rad=1.6",
                             arrowstyle="-|>", mutation_scale=18, lw=1.8))
ax.text(10.6, 2.5, "1 − β", ha="center", va="center", fontsize=15)
ax.set_title("ON/OFF Markov chain for one tower  (steady state: π_ON = α / (α + β) = a)",
             fontsize=16)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_markov_onoff.png"), dpi=200)
plt.close(fig)


# ---------------- Console summary ----------------
def row(label, a, N, scenario="A", pd=PD):
    lat, _ = simulate(a, N, scenario, pd=pd)
    m_mean = analytic_mean_latency(a, N, pd) * 1000
    m_rel = analytic_reliability(a, N, pd) * 100
    s_mean = lat.mean() * 1000
    s_rel = (lat <= DEADLINE + 1e-9).mean() * 100
    model_cols = (f"{m_mean:>8.0f} ms{m_rel:>9.1f}%" if scenario == "A"
                  else f"{'(none)':>11}{'(none)':>10}")
    meets = "yes" if s_rel >= 100 * TARGET else "no"
    print(f"{label:<44}{N:>3}{a:>7.3f}{pd:>6.2f}{model_cols}{s_mean:>8.0f} ms{s_rel:>8.1f}%{meets:>7}")


HEAD = (f"{'Case':<44}{'N':>3}{'a':>7}{'Pd':>6}{'Model mean':>11}{'Model<1s':>10}"
        f"{'Sim mean':>11}{'Sim<1s':>9}{'Meets':>7}")
LINE = "-" * len(HEAD)

print("\nRUN SETTINGS")
print(f"  Towers N tested ........ {N_LIST}")
print(f"  Sensing probability a .. {len(A_SWEEP)} values, {A_SWEEP[0]:.2f} to {A_SWEEP[-1]:.2f} (step 0.02)")
print(f"  Detection prob. Pd ..... {PD} for the plots (sensitivity table below)")
print(f"  Slot {TAU*1000:.0f} ms, alert delay {D*1000:.0f} ms, {TRIALS:,} trials per point")
print(f"  'Meets' = simulated share within {DEADLINE:.0f} s is at least {TARGET*100:.0f}% (3GPP target)")

print("\n1) BEST SETTING FOR EACH NETWORK SIZE  (Scenario A, a = 1/N)")
print(HEAD); print(LINE)
row("Most successful: sparse network (2 towers)", 1 / 2, 2)
row("Best setting: medium network (4 towers)", 1 / 4, 4)
row("Best setting: dense network (8 towers)", 1 / 8, 8)

print("\n2) WHAT HAPPENS WHEN a IS BADLY TUNED  (Scenario A)")
print(HEAD); print(LINE)
row("Too little sensing: 8 towers, a = 0.02", 0.02, 8)
row("Too much sensing: 8 towers, a = 0.5", 0.5, 8)
row("Too much sensing: 4 towers, a = 0.7", 0.7, 4)

print("\n3) MODEL ASSUMPTION BROKEN: STICKY ON/OFF  (4 towers, a = 1/4)")
print(HEAD); print(LINE)
row("Scenario A: independent ON/OFF (model)", 0.25, 4, "A")
row("Scenario B: sticky ON/OFF (no formula)", 0.25, 4, "B")

print("\n4) SENSITIVITY TO DETECTION PROBABILITY Pd  (4 towers, a = 1/4)")
print(HEAD); print(LINE)
for pd in [0.7, 0.8, 0.9, 0.95, 0.99]:
    row(f"Pd = {pd}", 0.25, 4, pd=pd)

print("\n5) MINIMUM Pd NEEDED TO MEET 99% WITHIN 1 s  (model, a = 1/N)")
K = int(np.floor((DEADLINE - D) / TAU + 1e-9))
for N in N_LIST:
    need = (1 - (1 - TARGET) ** (1 / K)) / (N * (1 / N) * (1 - 1 / N) ** (N - 1))
    verdict = "impossible, even with perfect detection" if need > 1 else ""
    print(f"  N = {N}:  Pd >= {need:.2f}   {verdict}")

print(f"\nPlots and full results (all {len(rows)} combinations) saved to {OUT}")
