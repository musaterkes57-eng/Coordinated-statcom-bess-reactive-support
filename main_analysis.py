"""
main_analysis.py
----------------
Main analysis: coordinated STATCOM and BESS reactive power OPF
for voltage stability enhancement -- IEEE 30-bus benchmark.

Reactive OPF method:
  Two-stage decoupled approach:
    Stage 1: AC Newton-Raphson power flow (pandapower)
    Stage 2: Reactive dispatch optimisation (scipy SLSQP)
  Reference: Capitanescu et al. (2011), Elec. Power Syst. Research 81(8)

Scenarios
---------
S0: Base case (normal load, no compensation)
S1: Heavy load (+40%), no compensation -- voltage stress
S2: Heavy load + STATCOM only (reactive OPF)
S3: Heavy load + BESS reactive support only (reactive OPF)
S4: Heavy load + Coordinated STATCOM + BESS (joint reactive OPF) [main]

Outputs (results/)
------------------
voltage_profile.png, l_index_profile.png, qv_curves.png
loss_voltage_bar.png, statcom_bess_dispatch.png
comprehensive_panel.png, summary_table.csv, dispatch_table.csv
"""

import os, copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

from system_data import (
    V_MIN_PU, V_MAX_PU, LOAD_SCALES,
    STATCOM_CANDIDATES, STATCOM_Q_MAX_MVAR, STATCOM_Q_MIN_MVAR, N_STATCOM_MAX,
    BESS_BUSES, BESS_P_MW, BESS_Q_MAX_MVAR,
    L_INDEX_WARNING, L_INDEX_CRITICAL,
)
from opf_engine import (
    build_base_network, run_powerflow, run_reactive_opf,
    compute_l_index, compute_qv_curve,
)

os.makedirs("results", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.30, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0,
})

BUS_RANGE = np.arange(1, 31)

SCENARIO_META = {
    "S0": {"label": "S0: Base case (normal load)",            "color": "#2C7BB6", "ls": "-"},
    "S1": {"label": "S1: Heavy load (140%), no comp.",         "color": "#D7191C", "ls": "-"},
    "S2": {"label": "S2: Heavy load + STATCOM (OPF)",          "color": "#F97106", "ls": "--"},
    "S3": {"label": "S3: Heavy load + BESS reactive (OPF)",    "color": "#984EA3", "ls": "-."},
    "S4": {"label": "S4: Heavy load + STATCOM+BESS (OPF)",     "color": "#1A9641", "ls": "-"},
}

# STATCOM candidate buses (0-indexed): 3 weakest buses from base case
STATCOM_BUSES_0IDX = [7, 17, 18]   # Buses 8, 18, 19 (1-indexed)
BESS_BUSES_0IDX    = [b - 1 for b in BESS_BUSES]

# ===========================================================================
# Section 1: Run all scenarios
# ===========================================================================
print("=" * 65)
print("  Coordinated STATCOM+BESS Reactive Power OPF")
print("  IEEE 30-Bus | scipy SLSQP | EN 50160 / IEEE 1547-2018")
print("=" * 65)

results = {}

# S0
print("\n[S0] Base case (normal load)...")
net_s0  = build_base_network(LOAD_SCALES["base"])
res_s0  = run_powerflow(net_s0)
lind_s0 = compute_l_index(net_s0)
results["S0"] = {**res_s0, **lind_s0,
                 "q_statcom": {}, "q_bess": {}}
print(f"  V_min={res_s0['v_min']:.4f} pu | Loss={res_s0['total_loss_mw']*1e3:.0f} kW | "
      f"L_max={lind_s0['L_max']:.4f} (Bus {lind_s0['L_max_bus']})")

# S1
print("[S1] Heavy load (+40%), no compensation...")
net_s1  = build_base_network(LOAD_SCALES["heavy"])
res_s1  = run_powerflow(net_s1)
lind_s1 = compute_l_index(net_s1)
results["S1"] = {**res_s1, **lind_s1,
                 "q_statcom": {}, "q_bess": {}}
print(f"  V_min={res_s1['v_min']:.4f} pu | Loss={res_s1['total_loss_mw']*1e3:.0f} kW | "
      f"L_max={lind_s1['L_max']:.4f} | Buses<{V_MIN_PU}: {res_s1['n_buses_below_vmin']}")

# S2: STATCOM only
print("[S2] Heavy load + STATCOM only (reactive OPF)...")
net_s2  = build_base_network(LOAD_SCALES["heavy"])
run_powerflow(net_s2)   # Initial PF for operating point
res_s2  = run_reactive_opf(net_s2,
            statcom_buses_0idx=STATCOM_BUSES_0IDX,
            bess_buses_0idx=[])
net_s2_pf = build_base_network(LOAD_SCALES["heavy"])
import pandapower as pp
for b, q in zip(STATCOM_BUSES_0IDX,
                [res_s2["q_statcom"].get(b+1, 0) for b in STATCOM_BUSES_0IDX]):
    pp.create_shunt(net_s2_pf, bus=b, q_mvar=-q, p_mw=0.0)
run_powerflow(net_s2_pf)
lind_s2 = compute_l_index(net_s2_pf)
results["S2"] = {**res_s2, **lind_s2}
print(f"  V_min={res_s2['v_min']:.4f} pu | Loss={res_s2['total_loss_mw']*1e3:.0f} kW | "
      f"L_max={lind_s2['L_max']:.4f}")
print(f"  STATCOM Q (MVAr): {res_s2['q_statcom']}")

# S3: BESS reactive only
print("[S3] Heavy load + BESS reactive support (reactive OPF)...")
net_s3  = build_base_network(LOAD_SCALES["heavy"])
run_powerflow(net_s3)
res_s3  = run_reactive_opf(net_s3,
            statcom_buses_0idx=[],
            bess_buses_0idx=BESS_BUSES_0IDX)
net_s3_pf = build_base_network(LOAD_SCALES["heavy"])
for b, q in zip(BESS_BUSES_0IDX,
                [res_s3["q_bess"].get(b+1, 0) for b in BESS_BUSES_0IDX]):
    pp.create_shunt(net_s3_pf, bus=b, q_mvar=-q, p_mw=0.0)
run_powerflow(net_s3_pf)
lind_s3 = compute_l_index(net_s3_pf)
results["S3"] = {**res_s3, **lind_s3}
print(f"  V_min={res_s3['v_min']:.4f} pu | Loss={res_s3['total_loss_mw']*1e3:.0f} kW | "
      f"L_max={lind_s3['L_max']:.4f}")
print(f"  BESS Q (MVAr): {res_s3['q_bess']}")

# S4: Coordinated STATCOM + BESS (main contribution)
print("[S4] Heavy load + Coordinated STATCOM + BESS (joint reactive OPF)...")
net_s4  = build_base_network(LOAD_SCALES["heavy"])
run_powerflow(net_s4)
res_s4  = run_reactive_opf(net_s4,
            statcom_buses_0idx=STATCOM_BUSES_0IDX,
            bess_buses_0idx=BESS_BUSES_0IDX)
net_s4_pf = build_base_network(LOAD_SCALES["heavy"])
for b, q in zip(STATCOM_BUSES_0IDX,
                [res_s4["q_statcom"].get(b+1, 0) for b in STATCOM_BUSES_0IDX]):
    pp.create_shunt(net_s4_pf, bus=b, q_mvar=-q, p_mw=0.0)
for b, q in zip(BESS_BUSES_0IDX,
                [res_s4["q_bess"].get(b+1, 0) for b in BESS_BUSES_0IDX]):
    pp.create_shunt(net_s4_pf, bus=b, q_mvar=-q, p_mw=0.0)
run_powerflow(net_s4_pf)
lind_s4 = compute_l_index(net_s4_pf)
results["S4"] = {**res_s4, **lind_s4}
print(f"  V_min={res_s4['v_min']:.4f} pu | Loss={res_s4['total_loss_mw']*1e3:.0f} kW | "
      f"L_max={lind_s4['L_max']:.4f}")
print(f"  STATCOM Q: {res_s4['q_statcom']}")
print(f"  BESS Q:    {res_s4['q_bess']}")

# ===========================================================================
# Section 2: Summary
# ===========================================================================
print("\n" + "=" * 65)
print("  SUMMARY OF RESULTS")
print("=" * 65)

summary_rows = []
for sc_id, meta in SCENARIO_META.items():
    r = results[sc_id]
    row = {
        "Scenario":         meta["label"],
        "V_min_(pu)":       round(r["v_min"],           4),
        "V_max_(pu)":       round(r["v_max"],           4),
        "Buses_below_Vmin": r["n_buses_below_vmin"],
        "Total_Loss_(kW)":  round(r["total_loss_mw"]*1e3, 0),
        "L_index_max":      round(r["L_max"],           4),
        "L_max_bus":        r["L_max_bus"],
        "Loss_reduction_%": round((1 - r["total_loss_mw"] /
                                   results["S1"]["total_loss_mw"]) * 100, 2)
                             if sc_id not in ["S0", "S1"] else "-",
    }
    summary_rows.append(row)
    print(f"\n  {meta['label']}")
    print(f"    V_min = {r['v_min']:.4f} pu | Loss = {r['total_loss_mw']*1e3:.0f} kW | "
          f"L_max = {r['L_max']:.4f} (Bus {r['L_max_bus']}) | "
          f"Buses<{V_MIN_PU}: {r['n_buses_below_vmin']}")

pd.DataFrame(summary_rows).to_csv("results/summary_table.csv",
                                    index=False, encoding="utf-8-sig")

dispatch_rows = []
for bus, q in results["S4"]["q_statcom"].items():
    dispatch_rows.append({"Device": f"STATCOM Bus {bus}", "Q_mvar": round(q, 3),
                           "Q_min_MVAr": STATCOM_Q_MIN_MVAR,
                           "Q_max_MVAr": STATCOM_Q_MAX_MVAR,
                           "Scenario": "S4 (Coordinated)"})
for bus, q in results["S4"]["q_bess"].items():
    dispatch_rows.append({"Device": f"BESS Bus {bus}", "Q_mvar": round(q, 3),
                           "Q_min_MVAr": -BESS_Q_MAX_MVAR.get(bus, 3),
                           "Q_max_MVAr":  BESS_Q_MAX_MVAR.get(bus, 3),
                           "Scenario": "S4 (Coordinated)"})
pd.DataFrame(dispatch_rows).to_csv("results/dispatch_table.csv",
                                    index=False, encoding="utf-8-sig")
print("\n  -> results/summary_table.csv  and  results/dispatch_table.csv  saved.")

# ===========================================================================
# Q-V curves
# ===========================================================================
print("\n[QV] Computing Q-V curves at three weakest buses (heavy load)...")
vm_s1_arr   = results["S1"]["vm_pu"]
weakest_0idx = np.argsort(vm_s1_arr)[:3].tolist()
net_for_qv   = build_base_network(LOAD_SCALES["heavy"])
run_powerflow(net_for_qv)
qv_data = {b: compute_qv_curve(net_for_qv, b)
           for b in weakest_0idx}
print(f"  Q-V curves computed for buses (1-idx): {[b+1 for b in weakest_0idx]}")

# ===========================================================================
# Figures
# ===========================================================================

# Fig. 1 -- Voltage profiles
fig, ax = plt.subplots(figsize=(13, 5))
for sc_id, meta in SCENARIO_META.items():
    ax.plot(BUS_RANGE, results[sc_id]["vm_pu"],
            color=meta["color"], ls=meta["ls"], lw=2.0,
            marker="o", markersize=3, label=meta["label"])
ax.axhline(V_MIN_PU, color="red",    ls="--", lw=1.5,
           label=f"$V_{{min}}$ = {V_MIN_PU} pu (EN 50160)")
ax.axhline(V_MAX_PU, color="orange", ls="--", lw=1.5,
           label=f"$V_{{max}}$ = {V_MAX_PU} pu")
for b in [b+1 for b in STATCOM_BUSES_0IDX]:
    ax.axvline(b, color="#F97106", ls=":", alpha=0.35, lw=1.2)
for b in BESS_BUSES:
    ax.axvline(b, color="#984EA3", ls=":", alpha=0.35, lw=1.2)
ax.set_xlabel("Bus Number"); ax.set_ylabel("Voltage Magnitude (pu)")
ax.set_title("IEEE 30-Bus: Voltage Profile — All Scenarios\n"
             "Coordinated STATCOM + BESS Reactive Power OPF (EN 50160 Limits)")
ax.set_xlim(1, 30); ax.set_xticks(BUS_RANGE); ax.set_xticklabels(BUS_RANGE, fontsize=8)
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig("results/voltage_profile.png", bbox_inches="tight")
plt.close(fig)
print("  -> results/voltage_profile.png")

# Fig. 2 -- L-index
fig, ax = plt.subplots(figsize=(13, 5))
for sc_id, meta in SCENARIO_META.items():
    ax.plot(BUS_RANGE, results[sc_id]["L_index"],
            color=meta["color"], ls=meta["ls"], lw=2.0,
            marker="s", markersize=3, label=meta["label"])
ax.axhline(L_INDEX_WARNING,  color="orange", ls="--", lw=1.5,
           label=f"Warning L = {L_INDEX_WARNING} (Moghavvemi & Omar 1998)")
ax.axhline(L_INDEX_CRITICAL, color="red",    ls="--", lw=1.5,
           label=f"Critical L = {L_INDEX_CRITICAL}")
ax.set_xlabel("Bus Number"); ax.set_ylabel("L-Index (Voltage Stability Index)")
ax.set_title("IEEE 30-Bus: L-Index VSI Profile\n"
             "Kessel & Glavitsch (1986) — 0 = Stable, 1 = Voltage Collapse")
ax.set_xlim(1, 30); ax.set_xticks(BUS_RANGE); ax.set_xticklabels(BUS_RANGE, fontsize=8)
ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig("results/l_index_profile.png", bbox_inches="tight")
plt.close(fig)
print("  -> results/l_index_profile.png")

# Fig. 3 -- Q-V curves
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
bus_cols = ["#D7191C", "#F97106", "#1A9641"]
for i, (bus_0, col) in enumerate(zip(weakest_0idx, bus_cols)):
    ax   = axes[i]
    qvd  = qv_data[bus_0]
    ax.plot(qvd["q_mvar"], qvd["v_pu"], color=col, lw=2.5, marker="o", markersize=4)
    ax.axhline(V_MIN_PU, color="red", ls="--", lw=1.5,
               label=f"$V_{{min}}$ = {V_MIN_PU} pu")
    ax.axvline(0, color="gray", ls=":", lw=1.0, alpha=0.6)
    # Mark optimal Q from S4
    q_opt = results["S4"]["q_statcom"].get(bus_0 + 1,
            results["S4"]["q_bess"].get(bus_0 + 1, None))
    if q_opt is not None:
        v_opt_idx = np.argmin(np.abs(qvd["q_mvar"] - q_opt))
        if v_opt_idx < len(qvd["v_pu"]):
            ax.scatter(q_opt, qvd["v_pu"][v_opt_idx],
                       s=80, color="#1A9641", zorder=5,
                       label=f"S4 optimal Q = {q_opt:.1f} MVAr")
    ax.set_xlabel("Reactive Injection Q (MVAr)")
    ax.set_ylabel("Bus Voltage (pu)")
    ax.set_title(f"Q-V Curve — Bus {bus_0+1}\n(#{i+1} Weakest, Heavy Load 140%)")
    ax.legend(fontsize=9)
fig.suptitle("Q-V Curves at Three Weakest Buses — IEEE 30-Bus\n"
             "Reactive Power Margin Assessment (Kundur 1994, Ch. 14)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig("results/qv_curves.png", bbox_inches="tight")
plt.close(fig)
print("  -> results/qv_curves.png")

# Fig. 4 -- Bar charts
sc_ids   = list(SCENARIO_META.keys())
sc_short = [f"S{i}" for i in range(5)]
bar_cols = [SCENARIO_META[sc]["color"] for sc in sc_ids]
losses   = [results[sc]["total_loss_mw"] * 1e3 for sc in sc_ids]
v_mins   = [results[sc]["v_min"]  for sc in sc_ids]
l_maxes  = [results[sc]["L_max"]  for sc in sc_ids]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, vals, ylabel, title, lim, lcol, lls in [
    (axes[0], losses,  "Total Active Loss (kW)",       "(a) Active Losses",        None,   None,     None),
    (axes[1], v_mins,  "Minimum Bus Voltage (pu)",     "(b) Minimum Bus Voltage",  V_MIN_PU, "red",  "--"),
    (axes[2], l_maxes, "Maximum L-Index",               "(c) Voltage Stability Index", L_INDEX_WARNING, "orange", "--"),
]:
    bars = ax.bar(sc_short, vals, color=bar_cols, alpha=0.85, edgecolor="white", lw=0.8)
    if lim:
        ax.axhline(lim, color=lcol, ls=lls, lw=1.5,
                   label=f"Limit = {lim}")
        ax.legend(fontsize=9)
    ax.set_ylabel(ylabel); ax.set_title(title)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
                f"{val:.4g}", ha="center", va="bottom", fontsize=9, fontweight="bold")

fig.suptitle("Performance Metrics — IEEE 30-Bus Coordinated STATCOM+BESS OPF",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig("results/loss_voltage_bar.png", bbox_inches="tight")
plt.close(fig)
print("  -> results/loss_voltage_bar.png")

# Fig. 5 -- Dispatch comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
bar_w = 0.30

sc_bus_sc = STATCOM_BUSES_0IDX
x_sc = np.arange(len(sc_bus_sc))
for i, (sc_id, col, lbl) in enumerate([
    ("S2", "#F97106", "S2: STATCOM only"),
    ("S4", "#1A9641", "S4: Coordinated"),
]):
    qs = [results[sc_id]["q_statcom"].get(b+1, 0) for b in sc_bus_sc]
    ax1.bar(x_sc + (i-0.5)*bar_w, qs, bar_w, label=lbl, color=col, alpha=0.85)
ax1.axhline(STATCOM_Q_MAX_MVAR, color="red",    ls="--", lw=1.2,
            label=f"$Q_{{max}}$ = {STATCOM_Q_MAX_MVAR} MVAr")
ax1.axhline(STATCOM_Q_MIN_MVAR, color="orange", ls="--", lw=1.2,
            label=f"$Q_{{min}}$ = {STATCOM_Q_MIN_MVAR} MVAr")
ax1.set_xticks(x_sc)
ax1.set_xticklabels([f"Bus {b+1}" for b in sc_bus_sc])
ax1.set_ylabel("Q (MVAr)"); ax1.set_title("STATCOM Reactive Dispatch\nS2 vs. S4")
ax1.legend(fontsize=9)

x_bs = np.arange(len(BESS_BUSES_0IDX))
for i, (sc_id, col, lbl) in enumerate([
    ("S3", "#984EA3", "S3: BESS only"),
    ("S4", "#1A9641", "S4: Coordinated"),
]):
    qb = [results[sc_id]["q_bess"].get(b+1, 0) for b in BESS_BUSES_0IDX]
    ax2.bar(x_bs + (i-0.5)*bar_w, qb, bar_w, label=lbl, color=col, alpha=0.85)
ax2.set_xticks(x_bs)
ax2.set_xticklabels([f"Bus {b+1}" for b in BESS_BUSES_0IDX])
ax2.set_ylabel("Q (MVAr)")
ax2.set_title("BESS Reactive Dispatch (IEEE 1547-2018 Cat. B)\nS3 vs. S4")
ax2.legend(fontsize=9)

fig.suptitle("Reactive Power Device Dispatch — Heavy Load (140%)\n"
             "IEEE 30-Bus STATCOM + BESS Coordination",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig("results/statcom_bess_dispatch.png", bbox_inches="tight")
plt.close(fig)
print("  -> results/statcom_bess_dispatch.png")

# Fig. 6 -- Comprehensive panel
fig = plt.figure(figsize=(16, 10))
gs  = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
ax_v  = fig.add_subplot(gs[0, :2])
ax_l  = fig.add_subplot(gs[1, :2])
ax_b1 = fig.add_subplot(gs[0, 2])
ax_b2 = fig.add_subplot(gs[1, 2])

for sc_id, meta in SCENARIO_META.items():
    ax_v.plot(BUS_RANGE, results[sc_id]["vm_pu"], color=meta["color"],
              ls=meta["ls"], lw=1.8, marker="o", markersize=3, label=meta["label"])
ax_v.axhline(V_MIN_PU, color="red", ls="--", lw=1.3,
             label=f"$V_{{min}}$ = {V_MIN_PU} pu")
ax_v.set_xlim(1,30); ax_v.set_xticks(BUS_RANGE); ax_v.set_xticklabels(BUS_RANGE, fontsize=7)
ax_v.set_ylabel("Voltage (pu)"); ax_v.set_xlabel("Bus Number")
ax_v.set_title("(a) Voltage Profile")
ax_v.legend(loc="lower left", fontsize=8, framealpha=0.9)

for sc_id, meta in SCENARIO_META.items():
    ax_l.plot(BUS_RANGE, results[sc_id]["L_index"], color=meta["color"],
              ls=meta["ls"], lw=1.8, marker="s", markersize=3, label=meta["label"])
ax_l.axhline(L_INDEX_WARNING, color="orange", ls="--", lw=1.3,
             label=f"Warning L = {L_INDEX_WARNING}")
ax_l.set_xlim(1,30); ax_l.set_xticks(BUS_RANGE); ax_l.set_xticklabels(BUS_RANGE, fontsize=7)
ax_l.set_ylabel("L-Index"); ax_l.set_xlabel("Bus Number")
ax_l.set_title("(b) L-Index (VSI)")
ax_l.legend(loc="upper right", fontsize=8, framealpha=0.9)

bars_b1 = ax_b1.bar(sc_short, losses, color=bar_cols, alpha=0.85, edgecolor="white")
ax_b1.set_ylabel("Loss (kW)"); ax_b1.set_title("(c) Active Power Losses")
for bar, val in zip(bars_b1, losses):
    ax_b1.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
               f"{val:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

bars_b2 = ax_b2.bar(sc_short, l_maxes, color=bar_cols, alpha=0.85, edgecolor="white")
ax_b2.axhline(L_INDEX_WARNING, color="orange", ls="--", lw=1.3,
              label=f"L warning = {L_INDEX_WARNING}")
ax_b2.set_ylabel("Max L-Index"); ax_b2.set_title("(d) Max L-Index (VSI)")
ax_b2.legend(fontsize=8)
for bar, val in zip(bars_b2, l_maxes):
    ax_b2.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.01,
               f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

fig.suptitle(
    "Coordinated STATCOM and BESS Reactive Power Optimization for Voltage Stability\n"
    "IEEE 30-Bus | Two-Stage Reactive OPF (scipy SLSQP) | "
    "IEEE 1547-2018 | L-Index: Kessel & Glavitsch (1986)",
    fontsize=11, fontweight="bold"
)
fig.savefig("results/comprehensive_panel.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print("  -> results/comprehensive_panel.png")

print("\n" + "=" * 65)
print("  All analyses complete. Check the 'results/' folder.")
print("=" * 65)
