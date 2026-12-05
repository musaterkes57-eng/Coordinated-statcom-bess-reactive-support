"""Regenerate the five numbered plots in the author's original manuscript."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "working" / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0070C0"
ORANGE = "#BE6822"
INK = "#293746"
GREY = "#758391"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 9.5, "axes.labelsize": 8.5,
                     "savefig.dpi": 260, "figure.facecolor": "white"})


def save(fig, name):
    # The narrow blue frame marks the updated graphic in the annotated Word.
    fig.patch.set_edgecolor(BLUE)
    fig.patch.set_linewidth(2.5)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.12,
                facecolor="white", edgecolor=BLUE)
    plt.close(fig)


screen = pd.read_csv(RESULTS / "stage2_opf_screen.csv")
screen = screen[(screen.network == "pglib_ieee30_v2307") &
                (screen.load_factor == 1.0) &
                (screen.status == "SCREENED_FEASIBLE")]
screen = screen.set_index("scenario")
assert list(screen.index) == ["S2", "S4"] or set(screen.index) == {"S2", "S4"}
kg = pd.read_csv(RESULTS / "stage3_kessel_glavitsch.csv")
kg = kg[(kg.network == "pglib_ieee30_v2307") & (kg.load_factor == 1.0)]
max_kg = kg.groupby("scenario").L_KG.max()

# Fig. 1: three original performance panels, with validated comparisons only.
fig, axs = plt.subplots(1, 3, figsize=(10.1, 3.22), constrained_layout=True)
labels = ("STATCOM\nS2", "STATCOM + BESS\nS4")
colors = (ORANGE, BLUE)
series = [(screen.loc[["S2", "S4"], "all_branch_loss_MW"].to_numpy(),
           "Total branch loss (MW)", "(a) Active loss", "{:.3f}"),
          (screen.loc[["S2", "S4"], "v_min_pu"].to_numpy(),
           "Minimum voltage (pu)", "(b) Voltage", "{:.3f}"),
          (max_kg.loc[["S2", "S4"]].to_numpy(),
           "Maximum KG L-index", "(c) Voltage stability index", "{:.3f}")]
for j, (y, ylabel, title, fmt) in enumerate(series):
    ax = axs[j]
    bars = [] if j == 1 else ax.bar([0, 1], y, color=colors, width=0.52)
    ax.set_xticks([0, 1], labels, fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0 if j != 1 else 0.94, max(y) * 1.15 if j != 1 else 1.06)
    if j == 1:
        ax.axhline(0.95, ls="--", lw=1, color=GREY)
        ax.scatter([0, 1], y, color=colors, s=65, zorder=4)
        ax.set_xlim(-.55, 1.55)
    for k, val in enumerate(y):
        x = k if j == 1 else bars[k].get_x() + bars[k].get_width()/2
        ax.annotate(fmt.format(val), (x, val), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("PGLib IEEE 30, nominal demand; common active-power schedule", fontsize=10)
save(fig, "figure1_validated_metrics.png")

# Fig. 2: bus-voltage traces from the stage-2 CSV.
vm = pd.read_csv(RESULTS / "stage2_bus_voltages.csv")
vm = vm[(vm.network == "pglib_ieee30_v2307") & (vm.load_factor == 1.0)]
fig, ax = plt.subplots(figsize=(9.6, 3.15), constrained_layout=True)
for s, c, marker in (("S2", ORANGE, "o"), ("S4", BLUE, "s")):
    v = vm[vm.scenario == s].sort_values("bus")
    ax.plot(v.bus, v.voltage_pu, marker=marker, ms=3.3, lw=1.8,
            color=c, label=s)
for limit in [0.95, 1.05]:
    ax.axhline(limit, ls="--", color=GREY, lw=1,
               label="Study limit" if limit == 0.95 else None)
ax.set(xlim=(1, 30), ylim=(0.94, 1.06), xlabel="Bus", ylabel="Voltage magnitude (pu)")
ax.set_xticks(np.arange(2, 31, 2))
ax.grid(alpha=.18)
ax.legend(ncol=3, fontsize=8, loc="lower left")
save(fig, "figure2_bus_voltage.png")

# Fig. 3: actual dispatch under the shared active schedule.
dispatch = pd.read_csv(RESULTS / "stage2_device_dispatch.csv")
dispatch = dispatch[(dispatch.network == "pglib_ieee30_v2307") &
                    (dispatch.load_factor == 1.0)]
fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.05), constrained_layout=True)
for ax, buses, prefix, subtitle in [
        (axs[0], [8, 18, 19], "STATCOM_", "(a) Installed STATCOMs"),
        (axs[1], [2, 22, 26], "BESS_", "(b) Existing BESS inverters")]:
    x = np.arange(3)
    for scenario, shift, color in (("S2", -0.18, ORANGE), ("S4", .18, BLUE)):
        q = [dispatch.loc[(dispatch.scenario == scenario) &
                          (dispatch.device == prefix+str(bus)), "Q_MVAr"].iloc[0]
             for bus in buses]
        ax.bar(x + shift, q, width=.35, color=color, label=scenario)
    ax.set_xticks(x, [f"Bus {bus}" for bus in buses])
    ax.set_title(subtitle)
    ax.set_ylabel("Reactive injection (MVAr)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, fontsize=8)
save(fig, "figure3_device_dispatch.png")

# Fig. 4: phasor/admittance Kessel–Glavitsch index at PQ buses.
fig, ax = plt.subplots(figsize=(9.6, 3.15), constrained_layout=True)
for s, c, marker in (("S2", ORANGE, "o"), ("S4", BLUE, "s")):
    z = kg[kg.scenario == s].sort_values("bus")
    ax.plot(z.bus, z.L_KG, marker=marker, ms=3.2, lw=1.8, color=c,
            label=s)
ax.axvline(30, ls=":", lw=1, color=GREY)
ax.set(xlim=(1, 30.5), ylim=(0, .16), xlabel="PQ bus", ylabel="Kessel–Glavitsch L-index")
ax.grid(alpha=.18)
ax.legend(loc="upper left", fontsize=8)
save(fig, "figure4_kessel_glavitsch.png")

# Fig. 5: local incremental injections around EACH actual OPF operating point.
qv = pd.read_csv(RESULTS / "stage3_local_qv_response.csv")
qv = qv[(qv.network == "pglib_ieee30_v2307") &
        (qv.load_factor == 1.0)]
fig, axs = plt.subplots(2, 2, figsize=(9.7, 5.25), constrained_layout=True)
for ax, bus in zip(axs.flat, [7, 8, 19, 30]):
    for s, c in (("S2", ORANGE), ("S4", BLUE)):
        d = qv[(qv.scenario == s) & (qv.target_bus == bus) &
               (qv.converged == True)].sort_values("additional_Q_injection_MVAr")
        ax.plot(d.additional_Q_injection_MVAr, d.target_voltage_pu,
                color=c, lw=1.7, label=s)
        zero = d[np.isclose(d.additional_Q_injection_MVAr, 0)]
        if not zero.empty:
            ax.plot([0], zero.target_voltage_pu, marker="o", color=c, ms=4.5)
    ax.axhline(0.95, ls="--", color=GREY, lw=.85)
    ax.axvline(0, ls=":", color=GREY, lw=.85)
    ax.set_title(f"Bus {bus}")
    ax.set(xlabel="Incremental Q (MVAr)", ylabel="Local voltage (pu)")
    ax.grid(alpha=.14)
axs[0, 0].legend(loc="best", ncol=2, fontsize=8)
save(fig, "figure5_local_reactive_voltage.png")

print("Five updated figures:", *[p.name for p in sorted(OUT.glob("*.png"))])
