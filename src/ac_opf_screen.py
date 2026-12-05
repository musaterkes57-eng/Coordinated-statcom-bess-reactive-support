"""Stage 2: exploratory AC OPF under explicitly shared active dispatch.

Run with Spyder F5.  Existing BESS P is fixed in EVERY scenario.  For each
network/load pair we first find an S2 active-power schedule and then freeze
every generator P when comparing S1/S2/S3/S4.  The original network's
generation cost curves serve as the OPF objective.  At fixed P, minimizing
the slack-generator cost also reduces total active power loss.

Non-convergence is reported as SOLVER_NO_SOLUTION, never as a mathematical
proof of infeasibility.  case_ieee30 uses placeholder line ampacities; its
thermal security CANNOT be inferred from these OPF solutions.
"""

from __future__ import annotations

import copy
from math import sqrt
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pandapower as pp

from study_config import BESS_P_MW, BESS_S_MVA, NETWORKS, V_MIN_PU, V_MAX_PU, load_network

OUT = Path(__file__).resolve().parent / "results"
LOAD_FACTORS = (1.0, 1.10, 1.20, 1.25, 1.30, 1.40)
STATCOM_BUSES = (8, 18, 19)  # Existing fixed site assumption; NOT optimized siting.
STATCOM_Q_BOUNDS = (-15.0, 20.0)
SCENARIOS = ("S1", "S2", "S3", "S4")
TOL = 1e-4


def build_ac_case(network: str, factor: float, scenario: str,
                  fixed_gen_p: np.ndarray | None = None):
    """Use constant-PQ injectors, inverter circle and genuine AC OPF bounds."""
    if network not in NETWORKS or scenario not in SCENARIOS:
        raise ValueError(f"Unknown network/scenario: {network}/{scenario}")
    net = load_network(network)
    net.load[["p_mw", "q_mvar"]] *= factor
    net.bus["min_vm_pu"] = V_MIN_PU
    net.bus["max_vm_pu"] = V_MAX_PU
    # The IEEE30 data start with PV-bus setpoints > the stated 1.05 pu limit.
    # These are only initial guesses in OPF; the reported change is explicit.
    net.gen["vm_pu"] = net.gen.vm_pu.clip(upper=V_MAX_PU)
    net.ext_grid["vm_pu"] = net.ext_grid.vm_pu.clip(upper=V_MAX_PU)
    if fixed_gen_p is not None:
        if len(fixed_gen_p) != len(net.gen):
            raise ValueError("Generator P schedule does not match network")
        net.gen["p_mw"] = fixed_gen_p
        net.gen["min_p_mw"] = fixed_gen_p
        net.gen["max_p_mw"] = fixed_gen_p

    for bus, p_mw in BESS_P_MW.items():
        s_mva = BESS_S_MVA[bus]
        q_max = sqrt(s_mva * s_mva - p_mw * p_mw)
        q_enabled = scenario in ("S3", "S4")
        pp.create_sgen(net, bus=bus - 1, p_mw=p_mw, q_mvar=0.0,
                       sn_mva=s_mva, name=f"BESS_{bus}",
                       controllable=q_enabled,
                       min_p_mw=p_mw, max_p_mw=p_mw,
                       min_q_mvar=-q_max if q_enabled else 0.0,
                       max_q_mvar=q_max if q_enabled else 0.0)
    if scenario in ("S2", "S4"):
        for bus in STATCOM_BUSES:
            pp.create_sgen(net, bus=bus - 1, p_mw=0.0, q_mvar=0.0,
                           name=f"STATCOM_{bus}", controllable=True,
                           min_p_mw=0.0, max_p_mw=0.0,
                           min_q_mvar=STATCOM_Q_BOUNDS[0],
                           max_q_mvar=STATCOM_Q_BOUNDS[1])
    return net


def evaluate_limits(net) -> tuple[list[str], bool]:
    """Post-check ALL material limits, including slack and BESS circle."""
    errs = []
    v = net.res_bus.vm_pu
    if (v < V_MIN_PU - TOL).any() or (v > V_MAX_PU + TOL).any():
        errs.append("bus_voltage")
    for kind in ("gen", "ext_grid", "sgen"):
        el, res = getattr(net, kind), getattr(net, f"res_{kind}")
        for unit, suffix in (("p_mw", "P"), ("q_mvar", "Q")):
            low, high = f"min_{unit}", f"max_{unit}"
            if low in el and high in el:
                rv = res[unit].to_numpy(dtype=float)
                if ((rv < el[low].to_numpy(dtype=float) - TOL) |
                    (rv > el[high].to_numpy(dtype=float) + TOL)).any():
                    errs.append(f"{kind}_{suffix}")
    for idx, dev in net.sgen.iterrows():
        if dev["name"].startswith("BESS_"):
            p, q = float(net.res_sgen.at[idx, "p_mw"]), float(net.res_sgen.at[idx, "q_mvar"])
            if abs(p - BESS_P_MW[int(dev["bus"] + 1)]) > TOL:
                errs.append("BESS_active_dispatch")
            if p * p + q * q > float(dev["sn_mva"])**2 + 1e-3:
                errs.append("BESS_inverter_circle")
    credible_lines = net.line.max_i_ka.between(0, 1e3, inclusive="neither")
    thermal_validated = bool(credible_lines.all())
    if (net.res_line.loading_percent.loc[credible_lines] > 100.0 + TOL).any():
        errs.append("line_overload")
    if (net.res_trafo.loading_percent > 100.0 + TOL).any():
        errs.append("transformer_overload")
    # MATPOWER conversion represents some branches as impedance elements.
    # pandapower OPF does not enforce their rating; validate after solving.
    for idx, res in net.res_impedance.iterrows():
        apparent = max(np.hypot(res.p_from_mw, res.q_from_mvar),
                       np.hypot(res.p_to_mw, res.q_to_mvar))
        if apparent > float(net.impedance.at[idx, "sn_mva"]) * (1 + TOL):
            errs.append("impedance_rating_postcheck")
    return sorted(set(errs)), thermal_validated


def independent_powerflow_check(net) -> tuple[float, str]:
    """Apply OPF injections as actual PF setpoints and compare bus voltages."""
    validation = copy.deepcopy(net)
    voltage_opf = net.res_bus.vm_pu.to_numpy(dtype=float).copy()
    validation.gen["p_mw"] = net.res_gen.p_mw.to_numpy(dtype=float)
    validation.gen["vm_pu"] = net.res_bus.vm_pu.loc[net.gen.bus].to_numpy(dtype=float)
    validation.ext_grid["vm_pu"] = net.res_bus.vm_pu.loc[net.ext_grid.bus].to_numpy(dtype=float)
    validation.sgen["p_mw"] = net.res_sgen.p_mw.to_numpy(dtype=float)
    validation.sgen["q_mvar"] = net.res_sgen.q_mvar.to_numpy(dtype=float)
    try:
        pp.runpp(validation, numba=False, algorithm="nr", enforce_q_lims=True,
                 tolerance_mva=1e-8, max_iteration=60)
        return float(np.max(np.abs(validation.res_bus.vm_pu.to_numpy() - voltage_opf))), "OK"
    except Exception as exc:
        return float("nan"), f"PF_FAILED: {str(exc)[:120]}"


def run_case(network: str, factor: float, scenario: str,
             fixed_p: np.ndarray | None) -> tuple[dict, object | None]:
    row = {"network": network, "load_factor": factor, "scenario": scenario,
           "active_schedule": "optimized_reference_S2" if fixed_p is None else "fixed_from_S2"}
    net = build_ac_case(network, factor, scenario, fixed_p)
    start = time.monotonic()
    try:
        pp.runopp(net, verbose=False, numba=False, init="flat",
                  suppress_warnings=True)
    except Exception as exc:
        row.update(status="SOLVER_NO_SOLUTION", error=f"{type(exc).__name__}: {exc}",
                   seconds=round(time.monotonic() - start, 3))
        return row, None
    if not net.OPF_converged:
        row.update(status="SOLVER_NO_SOLUTION", error="OPF_converged is false")
        return row, None

    issues, thermal_validated = evaluate_limits(net)
    max_vm_difference, pf_status = independent_powerflow_check(net)
    if pf_status != "OK" or not np.isfinite(max_vm_difference) or max_vm_difference > 1e-3:
        issues.append("independent_PF_mismatch")
    line_loss = float(net.res_line.pl_mw.sum())
    trafo_loss = float(net.res_trafo.pl_mw.sum())
    imp_loss = float(net.res_impedance.pl_mw.sum())
    row.update(status=("LIMIT_OR_PF_CHECK_FAILED" if issues else
                       "THERMAL_RATINGS_UNVERIFIED" if not thermal_validated else
                       "SCREENED_FEASIBLE"),
               limit_issues=";".join(issues),
               thermal_ratings_validated=thermal_validated,
               independent_pf_status=pf_status,
               max_opf_vs_pf_voltage_difference_pu=round(max_vm_difference, 7),
               v_min_pu=round(float(net.res_bus.vm_pu.min()), 6),
               v_max_pu=round(float(net.res_bus.vm_pu.max()), 6),
               line_loss_MW=round(line_loss, 6),
               transformer_loss_MW=round(trafo_loss, 6),
               impedance_loss_MW=round(imp_loss, 6),
               all_branch_loss_MW=round(line_loss + trafo_loss + imp_loss, 6),
               impedance_ratings_postchecked_not_OPF_enforced=bool(len(net.impedance)),
               max_line_loading_percent=round(float(net.res_line.loading_percent.max()), 4),
               max_trafo_loading_percent=(round(float(net.res_trafo.loading_percent.max()), 4)
                                          if len(net.trafo) else None),
               sgen_active_MW=round(float(net.res_sgen.p_mw.sum()), 6),
               slack_P_MW=round(float(net.res_ext_grid.p_mw.sum()), 6),
               objective_native_cost=round(float(net.res_cost), 6),
               seconds=round(time.monotonic() - start, 3))
    return row, net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, buses, devices, generation = [], [], [], []
    for network in NETWORKS:
        for factor in LOAD_FACTORS:
            reference, ref_net = run_case(network, factor, "S2", None)
            if ref_net is None or reference["status"] not in (
                    "SCREENED_FEASIBLE", "THERMAL_RATINGS_UNVERIFIED"):
                for scenario in SCENARIOS:
                    summary.append({"network": network, "load_factor": factor,
                                    "scenario": scenario, "status": "NO_VALID_S2_REFERENCE",
                                    "reference_error": reference.get("error", reference.get("limit_issues", ""))})
                print(network, factor, "NO_VALID_S2_REFERENCE", flush=True)
                continue
            fixed_p = ref_net.res_gen.p_mw.to_numpy(dtype=float).copy()
            for idx, p in enumerate(fixed_p):
                generation.append({"network": network, "load_factor": factor,
                                   "gen_bus": int(ref_net.gen.bus.iloc[idx]) + 1,
                                   "fixed_P_MW": round(float(p), 6)})
            for scenario in SCENARIOS:
                row, net = run_case(network, factor, scenario, fixed_p)
                summary.append(row)
                print(network, factor, scenario, row["status"],
                      row.get("all_branch_loss_MW", ""), flush=True)
                if net is None:
                    continue
                for idx, vm in net.res_bus.vm_pu.items():
                    buses.append({"network": network, "load_factor": factor,
                                  "scenario": scenario, "bus": int(idx) + 1,
                                  "voltage_pu": round(float(vm), 6)})
                for idx, unit in net.sgen.iterrows():
                    devices.append({"network": network, "load_factor": factor,
                                    "scenario": scenario, "device": unit["name"],
                                    "bus": int(unit["bus"]) + 1,
                                    "P_MW": round(float(net.res_sgen.at[idx, "p_mw"]), 6),
                                    "Q_MVAr": round(float(net.res_sgen.at[idx, "q_mvar"]), 6),
                                    "rated_MVA": (round(float(unit["sn_mva"]), 6)
                                                  if pd.notna(unit["sn_mva"]) else None)})
    pd.DataFrame(summary).to_csv(OUT / "stage2_opf_screen.csv", index=False)
    pd.DataFrame(buses).to_csv(OUT / "stage2_bus_voltages.csv", index=False)
    pd.DataFrame(devices).to_csv(OUT / "stage2_device_dispatch.csv", index=False)
    pd.DataFrame(generation).to_csv(OUT / "stage2_fixed_generation.csv", index=False)
    print("Completed. Read status and limit_issues before using ANY numerical result.")


if __name__ == "__main__":
    main()
