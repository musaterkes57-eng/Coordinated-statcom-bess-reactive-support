"""Stage 3: correct Kessel--Glavitsch L-index and matched local Q--V response.

Q--V here is an incremental injection response about EACH actual OPF state,
with all other device setpoints held constant. It is NOT a continuation
power-flow curve or a demonstrated saddle-node/collapse margin.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp

from ac_opf_screen import build_ac_case, run_case, OUT
from study_config import V_MIN_PU, V_MAX_PU

FACTOR_PROBES = (1.0, 1.20, 1.40)
LOCAL_BUSES = (7, 8, 19, 30)
Q_INJECTION_PROBES_MVAR = np.linspace(-15, 30, 31)


def recreate_pf(net):
    fixed = copy.deepcopy(net)
    fixed.gen["p_mw"] = net.res_gen.p_mw.to_numpy(dtype=float)
    fixed.gen["vm_pu"] = net.res_bus.vm_pu.loc[net.gen.bus].to_numpy(dtype=float)
    fixed.ext_grid["vm_pu"] = net.res_bus.vm_pu.loc[net.ext_grid.bus].to_numpy(dtype=float)
    fixed.sgen["p_mw"] = net.res_sgen.p_mw.to_numpy(dtype=float)
    fixed.sgen["q_mvar"] = net.res_sgen.q_mvar.to_numpy(dtype=float)
    pp.runpp(fixed, numba=False, enforce_q_lims=True, algorithm="nr",
             tolerance_mva=1e-8, max_iteration=60)
    if np.max(np.abs(fixed.res_bus.vm_pu.to_numpy() -
                     net.res_bus.vm_pu.to_numpy())) > 1e-3:
        raise RuntimeError("OPF solution differs from independently reconstructed PF")
    return fixed


def kg_l_index(net, network: str, load_factor: float, scenario: str):
    """F=-Y_LL^-1 Y_LG; L_j=|1 - sum_i F_ji V_Gi / V_Lj|."""
    internal = net._ppc["internal"]
    ybus = internal["Ybus"]
    phasor = internal["V"]
    g = np.r_[internal["ref"], internal["pv"]]
    l = internal["pq"]
    if len(g) == 0 or len(l) == 0:
        raise ValueError("No generator or PQ group for L-index")
    f_lg = -np.linalg.solve(ybus[l, :][:, l].toarray(),
                            ybus[l, :][:, g].toarray())
    index = np.abs(1.0 - (f_lg @ phasor[g]) / phasor[l])
    # Internal ppc bus numbers can be reordered; map through pandapower lookup.
    original_bus_ids = net.bus.index.to_numpy(dtype=int)
    lookup = net._pd2ppc_lookups["bus"]
    mapping = {int(lookup[bus]): int(bus) + 1 for bus in original_bus_ids
               if lookup[bus] >= 0}
    return [{"network": network, "load_factor": load_factor,
             "scenario": scenario, "bus": mapping[int(i)],
             "L_KG": round(float(x), 8),
             "definition": "phasor_admittance_Kessel_Glavitsch"}
            for i, x in zip(l, index)]


def local_qv_response(net, network: str, factor: float, scenario: str):
    rows = []
    for bus in LOCAL_BUSES:
        for q_probe in Q_INJECTION_PROBES_MVAR:
            trial = copy.deepcopy(net)
            # An *incremental* static generator at the target; Q=0 is the
            # exact optimized S2/S4 state, other controls remain unchanged.
            pp.create_sgen(trial, bus=bus - 1, p_mw=0.0,
                           q_mvar=float(q_probe), name="incremental_Q_probe")
            row = {"network": network, "load_factor": factor,
                   "scenario": scenario, "target_bus": bus,
                   "additional_Q_injection_MVAr": round(float(q_probe), 6)}
            try:
                pp.runpp(trial, numba=False, enforce_q_lims=True,
                         tolerance_mva=1e-8, max_iteration=60)
                v = trial.res_bus.vm_pu
                q_slack = float(trial.res_ext_grid.q_mvar.sum())
                ext = trial.ext_grid.iloc[0]
                row.update(converged=True,
                           target_voltage_pu=round(float(v.at[bus - 1]), 7),
                           system_min_voltage_pu=round(float(v.min()), 7),
                           bus_voltage_compliant=bool((v >= V_MIN_PU - 1e-5).all()
                                                      and (v <= V_MAX_PU + 1e-5).all()),
                           slack_Q_MVAr=round(q_slack, 5),
                           slack_Q_compliant=bool(float(ext.min_q_mvar) - 1e-4 <= q_slack
                                                  <= float(ext.max_q_mvar) + 1e-4))
            except Exception as exc:
                row.update(converged=False, error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref_file = OUT / "stage2_fixed_generation.csv"
    if not ref_file.exists():
        raise FileNotFoundError("Run ac_opf_screen.py first")
    ref = pd.read_csv(ref_file)
    indices, curves = [], []
    for network in sorted(ref.network.unique()):
        for factor in FACTOR_PROBES:
            schedule = ref[(ref.network == network) &
                           (np.isclose(ref.load_factor, factor))].sort_values("gen_bus")
            if schedule.empty:
                continue
            # The order in the source network is authoritative; do not sort
            # generator rows by bus index to reconstruct the fixed P vector.
            template = build_ac_case(network, factor, "S2")
            by_bus = dict(zip(schedule.gen_bus, schedule.fixed_P_MW))
            fixed_p = np.asarray([by_bus[int(bus) + 1] for bus in template.gen.bus],
                                 dtype=float)
            for scenario in ("S2", "S4"):
                row, opf = run_case(network, factor, scenario, fixed_p)
                if opf is None or row["status"] not in (
                        "SCREENED_FEASIBLE", "THERMAL_RATINGS_UNVERIFIED"):
                    print(network, factor, scenario, "skipped:", row["status"])
                    continue
                state = recreate_pf(opf)
                indices.extend(kg_l_index(state, network, factor, scenario))
                curves.extend(local_qv_response(state, network, factor, scenario))
                own = [x for x in indices if x["network"] == network and
                       x["load_factor"] == factor and x["scenario"] == scenario]
                worst = max(own, key=lambda x: x["L_KG"])
                print(network, factor, scenario, "KG max", worst["L_KG"],
                      "bus", worst["bus"], flush=True)
    pd.DataFrame(indices).to_csv(OUT / "stage3_kessel_glavitsch.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "stage3_local_qv_response.csv", index=False)
    print("Q-V responses are local injections, NOT collapse margins.")


if __name__ == "__main__":
    main()
