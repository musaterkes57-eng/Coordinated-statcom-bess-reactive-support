"""Exploratory, solver-dependent feasible-load scan on the rated PGLib case.

For each load point choose S2's generator P schedule when its AC OPF solves;
otherwise use S4's P schedule.  Then freeze P for all four Q-control cases.
An unsuccessful OPF is not proof of infeasibility or a voltage-collapse nose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ac_opf_screen import OUT, run_case

NETWORK = "pglib_ieee30_v2307"
LOAD_FACTORS = np.round(np.arange(1.00, 1.101, 0.01), 2)
ACCEPTED = {"SCREENED_FEASIBLE", "THERMAL_RATINGS_UNVERIFIED"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for factor in LOAD_FACTORS:
        ref_from = None
        ref = None
        for candidate in ("S2", "S4"):
            result, net = run_case(NETWORK, float(factor), candidate, None)
            if net is not None and result["status"] in ACCEPTED:
                ref_from, ref = candidate, net
                break
        if ref is None:
            for scenario in ("S1", "S2", "S3", "S4"):
                rows.append({"network": NETWORK, "load_factor": factor,
                             "scenario": scenario, "status": "NO_FEASIBLE_REFERENCE_FOUND"})
            print(factor, "no feasible reference", flush=True)
            continue
        gen_p = ref.res_gen.p_mw.to_numpy(dtype=float).copy()
        for scenario in ("S1", "S2", "S3", "S4"):
            row, net = run_case(NETWORK, float(factor), scenario, gen_p)
            row["P_reference_scenario"] = ref_from
            row["generation_P_MW_sum"] = round(float(gen_p.sum()), 6)
            rows.append(row)
        statuses = ", ".join(f"{r['scenario']}:{r['status']}" for r in rows[-4:])
        print(factor, f"P from {ref_from}", statuses, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stage4_pglib_load_scan.csv", index=False)
    valid = out[out.status == "SCREENED_FEASIBLE"]
    if not valid.empty:
        print("Max sampled feasible factor (not a proved nose/limit):")
        print(valid.groupby("scenario").load_factor.max().to_string())


if __name__ == "__main__":
    main()
