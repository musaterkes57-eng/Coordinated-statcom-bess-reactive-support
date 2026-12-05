"""Corrective N-1 AC-OPF screen on rated PGLib IEEE30 v23.07.

For each single physical branch outage, re-optimize the available voltage
setpoints and reactive injections.  Hold all non-slack generator active powers
at the common S2 schedule; hold existing BESS active power at 5/8/6 MW.  The
same correction policy is applied to S2 and S4.  This is a post-contingency
feasibility screen, not preventive SCOPF or a dynamic response simulation.

Run ac_opf_screen.py first, then run this file with Spyder F5.  Inspect
results/stage5_pglib_n1_corrective.csv before quoting any aggregate count.
"""

from __future__ import annotations

from math import sqrt
import time

import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.topology import unsupplied_buses

from ac_opf_screen import (
    OUT, build_ac_case, evaluate_limits, independent_powerflow_check, run_case,
)
from study_config import BESS_P_MW, BESS_S_MVA

NETWORK = "pglib_ieee30_v2307"
LOAD_FACTOR = 1.0
BRANCH_TYPES = ("line", "trafo", "impedance")
# This site was chosen ex ante by the base-case, equal-MVAr comparison in
# capacity_matched.py, not selected anew for every outage.
EXTRA_STATCOM_BUS = 25
EXTRA_SCENARIO = "S2_plus_equal_MVAr_STATCOM25"
COLOCATED_SCENARIO = "S2_plus_colocated_equal_MVAr_STATCOM"
EXTRA_Q_RATING_MVAR = sum(sqrt(BESS_S_MVA[bus]**2 - p**2)
                           for bus, p in BESS_P_MW.items())
SCENARIOS_TO_COMPARE = ("S2", "S4", EXTRA_SCENARIO, COLOCATED_SCENARIO)


def shared_active_schedule() -> np.ndarray:
    path = OUT / "stage2_fixed_generation.csv"
    if not path.exists():
        raise FileNotFoundError("Run ac_opf_screen.py before corrective_contingency.py")
    df = pd.read_csv(path)
    matched = df[(df.network == NETWORK) & np.isclose(df.load_factor, LOAD_FACTOR)]
    template = build_ac_case(NETWORK, LOAD_FACTOR, "S2")
    bus_to_p = dict(zip(matched.gen_bus, matched.fixed_P_MW))
    if len(matched) != len(template.gen) or len(bus_to_p) != len(template.gen):
        raise RuntimeError("Common S2 active power schedule is incomplete or duplicated")
    return np.array([bus_to_p[int(bus) + 1] for bus in template.gen.bus], dtype=float)


def outages(net):
    """Generate every original physical branch once in reproducible order."""
    for kind in BRANCH_TYPES:
        for idx, branch in getattr(net, kind).iterrows():
            left = "hv_bus" if kind == "trafo" else "from_bus"
            right = "lv_bus" if kind == "trafo" else "to_bus"
            yield kind, idx, int(branch[left]) + 1, int(branch[right]) + 1


def build_trial(scenario: str, fixed_p: np.ndarray):
    base = "S2" if scenario in (EXTRA_SCENARIO, COLOCATED_SCENARIO) else scenario
    net = build_ac_case(NETWORK, LOAD_FACTOR, base, fixed_p)
    if scenario == EXTRA_SCENARIO:
        pp.create_sgen(net, bus=EXTRA_STATCOM_BUS - 1, p_mw=0.0, q_mvar=0.0,
                       controllable=True, min_p_mw=0.0, max_p_mw=0.0,
                       min_q_mvar=-EXTRA_Q_RATING_MVAR,
                       max_q_mvar=EXTRA_Q_RATING_MVAR,
                       name=f"additional_STATCOM_at_{EXTRA_STATCOM_BUS}")
    if scenario == COLOCATED_SCENARIO:
        for bus, p in BESS_P_MW.items():
            q = sqrt(BESS_S_MVA[bus]**2 - p**2)
            pp.create_sgen(net, bus=bus - 1, p_mw=0.0, q_mvar=0.0,
                           controllable=True, min_p_mw=0.0, max_p_mw=0.0,
                           min_q_mvar=-q, max_q_mvar=q,
                           name=f"colocated_STATCOM_at_{bus}")
    return net


def corrective_screen(scenario: str, fixed_p: np.ndarray) -> list[dict]:
    if scenario in (EXTRA_SCENARIO, COLOCATED_SCENARIO):
        # The rating-matched alternative's pre-contingency case must itself
        # pass all of the same checks before we screen its outage cases.
        net = build_trial(scenario, fixed_p)
        pp.runopp(net, verbose=False, numba=False, init="flat",
                  suppress_warnings=True)
        issues, _ = evaluate_limits(net)
        delta, pf_status = independent_powerflow_check(net)
        if issues or pf_status != "OK" or delta > 1e-3:
            raise RuntimeError(f"Invalid {scenario} base OPF: {issues}, {pf_status}")
    else:
        reference, _ = run_case(NETWORK, LOAD_FACTOR, scenario, fixed_p)
        if reference["status"] != "SCREENED_FEASIBLE":
            raise RuntimeError(f"Base OPF invalid for {scenario}: {reference['status']}")
    template = build_trial(scenario, fixed_p)
    rows = []
    for kind, idx, first, second in outages(template):
        net = build_trial(scenario, fixed_p)
        getattr(net, kind).at[idx, "in_service"] = False
        row = {"network": NETWORK, "load_factor": LOAD_FACTOR,
               "scenario": scenario, "outage_type": kind,
               "outage_index": int(idx), "from_bus": first, "to_bus": second,
               "correction_policy": "P_gen_fixed_from_S2_BESS_P_fixed_Q_and_V_optimized",
               "extra_STATCOM_bus": EXTRA_STATCOM_BUS if scenario == EXTRA_SCENARIO else None,
               "extra_STATCOM_buses": ("2,22,26" if scenario == COLOCATED_SCENARIO
                                        else str(EXTRA_STATCOM_BUS) if scenario == EXTRA_SCENARIO
                                        else None),
               "extra_STATCOM_Q_nameplate_MVAr": (
                   round(EXTRA_Q_RATING_MVAR, 6)
                   if scenario in (EXTRA_SCENARIO, COLOCATED_SCENARIO) else None)}
        start = time.monotonic()
        try:
            # An island that has no slack is outside this one-slack correction
            # model.  Test connectivity before interpreting OPF failure.
            unsupplied = unsupplied_buses(net)
            if unsupplied:
                row.update(status="ISLANDED_OR_UNSUPPLIED",
                           n_unsupplied_buses=len(unsupplied))
            else:
                pp.runopp(net, verbose=False, numba=False, init="flat",
                          suppress_warnings=True)
                if not net.OPF_converged:
                    row.update(status="SOLVER_NO_SOLUTION",
                               error="OPF_converged is false")
                else:
                    issues, rated_lines = evaluate_limits(net)
                    difference, pf_status = independent_powerflow_check(net)
                    if pf_status != "OK" or not np.isfinite(difference) or difference > 1e-3:
                        issues.append("independent_PF_mismatch")
                    branch_loss = sum(float(getattr(net, f"res_{part}").pl_mw.sum())
                                      for part in BRANCH_TYPES)
                    row.update(status=("LIMIT_OR_PF_CHECK_FAILED" if issues else
                                       "THERMAL_RATINGS_UNVERIFIED" if not rated_lines else
                                       "SCREENED_FEASIBLE"),
                               limit_issues=";".join(sorted(set(issues))),
                               independent_pf_status=pf_status,
                               max_opf_vs_pf_voltage_difference_pu=round(difference, 7),
                               v_min_pu=round(float(net.res_bus.vm_pu.min()), 6),
                               v_max_pu=round(float(net.res_bus.vm_pu.max()), 6),
                               all_branch_loss_MW=round(branch_loss, 6),
                               impedance_ratings_postchecked_not_OPF_enforced=bool(len(net.impedance)),
                               max_line_loading_percent=round(
                                   float(net.res_line.loading_percent.max()), 4))
        except Exception as exc:
            row.update(status="SOLVER_NO_SOLUTION",
                       error=f"{type(exc).__name__}: {str(exc)[:180]}")
        row["seconds"] = round(time.monotonic() - start, 3)
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed_p = shared_active_schedule()
    results = []
    for scenario in SCENARIOS_TO_COMPARE:
        rows = corrective_screen(scenario, fixed_p)
        results.extend(rows)
        print(scenario, pd.Series([r["status"] for r in rows]).value_counts().to_dict(),
              flush=True)
    result = pd.DataFrame(results)
    result.to_csv(OUT / "stage5_pglib_n1_corrective.csv", index=False)
    pair_keys = ["outage_type", "outage_index", "from_bus", "to_bus"]
    indexed = {name: result[result.scenario == name].set_index(pair_keys)
               for name in SCENARIOS_TO_COMPARE}
    if any(not indexed["S2"].index.equals(item.index) for item in indexed.values()):
        raise RuntimeError("Outage catalogs differ; cannot form paired comparison")
    paired = indexed["S2"][["status", "all_branch_loss_MW"]].join(
        indexed["S4"][["status", "all_branch_loss_MW"]],
        lsuffix="_S2", rsuffix="_S4")
    paired = paired.join(indexed[EXTRA_SCENARIO][
        ["status", "all_branch_loss_MW"]].rename(columns={
            "status": "status_extra_STATCOM25",
            "all_branch_loss_MW": "all_branch_loss_MW_extra_STATCOM25"}))
    paired = paired.join(indexed[COLOCATED_SCENARIO][
        ["status", "all_branch_loss_MW"]].rename(columns={
            "status": "status_colocated_STATCOM",
            "all_branch_loss_MW": "all_branch_loss_MW_colocated_STATCOM"}))
    paired["loss_difference_S2_minus_S4_MW"] = (
        paired.all_branch_loss_MW_S2 - paired.all_branch_loss_MW_S4)
    paired.reset_index().to_csv(OUT / "stage5_pglib_n1_corrective_paired.csv", index=False)
    both = ((paired.status_S2 == "SCREENED_FEASIBLE") &
            (paired.status_S4 == "SCREENED_FEASIBLE"))
    print(f"Paired screened-feasible outages: {int(both.sum())}/{len(paired)}")
    if both.any():
        print("S2−S4 branch-loss difference over feasible pairs (MW):",
              paired.loc[both, "loss_difference_S2_minus_S4_MW"].describe().to_dict())
    compare = ((paired.status_S4 == "SCREENED_FEASIBLE") &
               (paired.status_extra_STATCOM25 == "SCREENED_FEASIBLE"))
    print(f"S4 and extra STATCOM both screened-feasible: {int(compare.sum())}/{len(paired)}")
    if compare.any():
        difference = (paired.loc[compare, "all_branch_loss_MW_extra_STATCOM25"] -
                      paired.loc[compare, "all_branch_loss_MW_S4"])
        print("Extra STATCOM−S4 branch-loss difference on valid pairs (MW):",
              difference.describe().to_dict())
    colocated_status_match = (paired.status_S4 == paired.status_colocated_STATCOM)
    both_colocated = ((paired.status_S4 == "SCREENED_FEASIBLE") &
                      (paired.status_colocated_STATCOM == "SCREENED_FEASIBLE"))
    print(f"S4 vs colocated equal-MVAr STATCOM status agreements: "
          f"{int(colocated_status_match.sum())}/{len(paired)}")
    if both_colocated.any():
        delta = (paired.loc[both_colocated, "all_branch_loss_MW_S4"] -
                 paired.loc[both_colocated, "all_branch_loss_MW_colocated_STATCOM"])
        print("Maximum absolute paired branch-loss difference (MW):",
              float(delta.abs().max()))
    print("Post-contingency reactive correction; not preventive SCOPF.")


if __name__ == "__main__":
    main()
