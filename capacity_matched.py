"""Stage 4 control: is BESS Q better than equal extra STATCOM MVAr?

The comparison matches nameplate reactive headroom only.  It does NOT
establish equal capital costs, installation feasibility, or battery
opportunity cost.  The best site is chosen among explicitly listed buses.
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pandapower as pp

from ac_opf_screen import (
    OUT, build_ac_case, evaluate_limits, independent_powerflow_check, run_case,
)
from study_config import BESS_P_MW, BESS_S_MVA

CANDIDATE_SITES = (7, 8, 18, 19, 25, 29, 30)
CASES = (("case30", 1.00), ("case30", 1.20),
         ("case_ieee30", 1.00), ("case_ieee30", 1.20), ("case_ieee30", 1.40),
         ("pglib_ieee30_v2307", 1.00), ("pglib_ieee30_v2307", 1.20),
         ("pglib_ieee30_v2307", 1.40))


def main():
    ref = pd.read_csv(OUT / "stage2_fixed_generation.csv")
    screen = pd.read_csv(OUT / "stage2_opf_screen.csv")
    rating = sum(sqrt(BESS_S_MVA[b] ** 2 - p ** 2)
                 for b, p in BESS_P_MW.items())
    rows = []
    for network, factor in CASES:
        schedule = ref[(ref.network == network) &
                       np.isclose(ref.load_factor, factor)]
        if schedule.empty:
            print(network, factor, "no valid S2 reference")
            continue
        template = build_ac_case(network, factor, "S2")
        by_bus = dict(zip(schedule.gen_bus, schedule.fixed_P_MW))
        fixed_p = np.asarray([by_bus[int(bus) + 1] for bus in template.gen.bus],
                             dtype=float)
        s4 = screen[(screen.network == network) &
                    np.isclose(screen.load_factor, factor) &
                    (screen.scenario == "S4")].iloc[0]
        for bus in CANDIDATE_SITES:
            net = build_ac_case(network, factor, "S2", fixed_p)
            pp.create_sgen(net, bus=bus - 1, p_mw=0.0, q_mvar=0.0,
                           controllable=True, min_p_mw=0.0, max_p_mw=0.0,
                           min_q_mvar=-rating, max_q_mvar=rating,
                           name=f"additional_STATCOM_at_{bus}")
            row = {"network": network, "load_factor": factor, "candidate_bus": bus,
                   "extra_STATCOM_Q_rating_MVAr": round(rating, 6),
                   "BESS_Q_total_headroom_MVAr": round(rating, 6),
                   "S4_branch_loss_MW": s4.all_branch_loss_MW,
                   "S4_v_min_pu": s4.v_min_pu,
                   "matching": "equal_Q_rating_only_not_equal_cost"}
            start = time.monotonic()
            try:
                pp.runopp(net, verbose=False, numba=False, init="flat",
                          suppress_warnings=True)
                issues, thermal_known = evaluate_limits(net)
                diff, pf_status = independent_powerflow_check(net)
                if pf_status != "OK" or not np.isfinite(diff) or diff > 1e-3:
                    issues.append("independent_PF_mismatch")
                loss = float(net.res_line.pl_mw.sum() + net.res_trafo.pl_mw.sum()
                             + net.res_impedance.pl_mw.sum())
                row.update(status="FAILED_CHECK" if issues else
                           "THERMAL_RATINGS_UNVERIFIED" if not thermal_known else
                           "SCREENED_FEASIBLE",
                           issues=";".join(issues),
                           extra_STATCOM_Q_dispatched_MVAr=round(float(net.res_sgen.q_mvar.iloc[-1]), 6),
                           branch_loss_MW=round(loss, 6),
                           min_voltage_pu=round(float(net.res_bus.vm_pu.min()), 6),
                           best_possible_BESS_advantage_vs_this_site_MW=round(loss - s4.all_branch_loss_MW, 6),
                           max_OPF_PF_volt_difference_pu=round(diff, 7))
            except Exception as exc:
                row.update(status="SOLVER_NO_SOLUTION", error=f"{type(exc).__name__}: {exc}")
            row["seconds"] = round(time.monotonic() - start, 3)
            rows.append(row)
            print(network, factor, bus, row["status"],
                  row.get("branch_loss_MW", ""), flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "stage4_capacity_matched.csv", index=False)
    valid = result[result.status.isin(("SCREENED_FEASIBLE", "THERMAL_RATINGS_UNVERIFIED"))]
    print("\nBest extra STATCOM site under equal reactive MVAr (costs not equal):")
    if not valid.empty:
        print(valid.sort_values("branch_loss_MW").groupby(
            ["network", "load_factor"], as_index=False).first()[
            ["network", "load_factor", "candidate_bus", "branch_loss_MW",
             "S4_branch_loss_MW", "best_possible_BESS_advantage_vs_this_site_MW"]
        ].to_string(index=False))


if __name__ == "__main__":
    main()
