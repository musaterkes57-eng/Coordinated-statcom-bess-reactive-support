"""Publication-style diagnostic plots; every caption states the evidence limit."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ac_opf_screen import OUT


def main():
    pf = pd.read_csv(OUT / "stage2_opf_screen.csv")
    good = pf[pf.status.isin(("SCREENED_FEASIBLE", "THERMAL_RATINGS_UNVERIFIED"))]
    x = good.pivot(index=["network", "load_factor"], columns="scenario",
                   values="all_branch_loss_MW").reset_index()
    x["gain_kW"] = (x["S2"] - x["S4"]) * 1000
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), sharey=False)
    titles = (("case30", "pandapower case30\nwith branch ratings"),
              ("case_ieee30", "pandapower case_ieee30\nline ratings unavailable"),
              ("pglib_ieee30_v2307", "PGLib IEEE30 v23.07\nbranch ratings present"))
    for ax, (key, title) in zip(axes, titles):
        d = x[(x.network == key) & x.gain_kW.notna()]
        ax.plot(d.load_factor, d.gain_kW, "o-", color="#096a83", linewidth=1.8,
                markersize=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Load multiplier")
        ax.set_ylabel("S2 − S4 branch losses (kW)")
        ax.grid(alpha=0.22)
        ax.set_xlim(0.98, 1.43)
        if not d.empty:
            ax.set_ylim(0, float(d.gain_kW.max()) * 1.20)
    fig.suptitle("Fixed BESS P and common generator P within each load point",
                 fontsize=11)
    fig.text(0.5, 0.005,
             "Exploratory AC OPF: numbers from different networks cannot be pooled; no global-optimum claim.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(OUT / "exploratory_loss_difference.png", dpi=210)
    plt.close(fig)

    qv = pd.read_csv(OUT / "stage3_local_qv_response.csv")
    selection = qv[(qv.network == "pglib_ieee30_v2307") &
                   np.isclose(qv.load_factor, 1.0) &
                   (qv.target_bus == 30) & qv.converged]
    if not selection.empty:
        fig, ax = plt.subplots(figsize=(6.3, 4.2))
        for scenario, color in (("S2", "#c44e52"), ("S4", "#1b8065")):
            d = selection[selection.scenario == scenario].sort_values(
                "additional_Q_injection_MVAr")
            ax.plot(d.additional_Q_injection_MVAr, d.target_voltage_pu,
                    linestyle=":", linewidth=1.5, color=color, alpha=0.75,
                    label=f"{scenario} local PF response")
            valid = d[d.bus_voltage_compliant & d.slack_Q_compliant]
            ax.scatter(valid.additional_Q_injection_MVAr,
                       valid.target_voltage_pu, s=30, facecolor=color,
                       edgecolor="white", zorder=4,
                       label=f"{scenario} passed checked voltage/Q limits")
            origin = d[np.isclose(d.additional_Q_injection_MVAr, 0)]
            if not origin.empty:
                ax.scatter([0], origin.target_voltage_pu, color=color,
                           s=65, zorder=4)
        ax.axhline(0.95, color="#777777", linestyle="--", linewidth=1,
                   label="Study voltage floor (0.95 pu)")
        ax.axvline(0, color="#aaaaaa", linewidth=0.8)
        ax.set(xlabel="Additional Q injection at bus 30 (MVAr)",
               ylabel="Bus 30 voltage (pu)",
               title="PGLib IEEE30 at 100% load: local Q–V response")
        ax.set_xlim(-6, 9)
        ax.set_ylim(0.92, 1.03)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.22)
        fig.text(0.5, 0.005,
                 "Filled points pass voltage and slack Q checks. Dashed response can violate limits; no collapse margin is inferred.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(OUT / "pglib_local_qv_bus30.png", dpi=210)
        plt.close(fig)
    print("Diagnostic figures written to", OUT)


if __name__ == "__main__":
    main()
