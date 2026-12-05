"""Preventive N-1 screen on a rated 30-bus network at its base load.

One branch is removed at a time while generator P/V and device Q retain the
pre-contingency setpoints. This tests *fixed-control* robustness only; it is
not corrective N-1 security-constrained OPF. Non-convergence is recorded.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pandapower as pp

from ac_opf_screen import OUT, build_ac_case, evaluate_limits, run_case
from stability_checks import recreate_pf

NETWORK = "pglib_ieee30_v2307"
LOAD_FACTOR = 1.0


def main():
    ref = pd.read_csv(OUT / "stage2_fixed_generation.csv")
    schedule = ref[(ref.network == NETWORK) &
                   np.isclose(ref.load_factor, LOAD_FACTOR)]
    template = build_ac_case(NETWORK, LOAD_FACTOR, "S2")
    by_bus = dict(zip(schedule.gen_bus, schedule.fixed_P_MW))
    fixed_p = np.asarray([by_bus[int(bus) + 1] for bus in template.gen.bus],
                         dtype=float)
    rows = []
    for scenario in ("S2", "S4"):
        row, opf = run_case(NETWORK, LOAD_FACTOR, scenario, fixed_p)
        if row["status"] != "SCREENED_FEASIBLE":
            raise RuntimeError(f"Cannot screen N-1: {scenario}: {row['status']}")
        initial = recreate_pf(opf)
        for kind in ("line", "trafo", "impedance"):
            for idx, branch in getattr(initial, kind).iterrows():
                trial = copy.deepcopy(initial)
                getattr(trial, kind).at[idx, "in_service"] = False
                report = {"network": NETWORK, "load_factor": LOAD_FACTOR,
                          "scenario": scenario, "outage_type": kind,
                          "outage_index": int(idx),
                          "from_bus": int(branch["from_bus" if kind != "trafo"
                                                 else "hv_bus"]) + 1,
                          "to_bus": int(branch["to_bus" if kind != "trafo"
                                               else "lv_bus"]) + 1}
                try:
                    pp.runpp(trial, numba=False, algorithm="nr", enforce_q_lims=True,
                             tolerance_mva=1e-8, max_iteration=60)
                    volt = trial.res_bus.vm_pu.to_numpy(dtype=float)
                    if not np.isfinite(volt).all():
                        report.update(status="ISLANDED_OR_UNSUPPLIED")
                    else:
                        violations, ratings = evaluate_limits(trial)
                        report.update(status=("LIMIT_VIOLATIONS" if violations else
                                              "THERMAL_RATINGS_UNVERIFIED" if not ratings else
                                              "SCREENED_FEASIBLE"),
                                      violations=";".join(violations),
                                      v_min_pu=round(float(min(volt)), 6),
                                      v_max_pu=round(float(max(volt)), 6))
                except Exception as exc:
                    report.update(status="POWER_FLOW_FAILED",
                                  error=f"{type(exc).__name__}: {exc}")
                rows.append(report)
        print(scenario, pd.Series([r["status"] for r in rows
                                   if r["scenario"] == scenario]).value_counts().to_dict(),
              flush=True)
    pd.DataFrame(rows).to_csv(OUT / "stage4_pglib_n1_fixed_controls.csv", index=False)
    print("Preventive fixed-control N-1 only; correction/re-dispatch was not optimized.")


if __name__ == "__main__":
    main()
