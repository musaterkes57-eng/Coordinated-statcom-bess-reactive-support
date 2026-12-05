"""Spyder-ready baseline audit: run this file (F5) for two 30-bus data sets.

This is a feasibility/data-provenance check, not an OPF implementation.
It produces results/stage1_network_audit.csv and stage1_scenarios.csv next
to this source file regardless of Spyder's working directory.
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pandapower as pp
import scipy

from study_config import (
    BESS_P_MW, BESS_S_MVA, LOAD_FACTORS, NETWORKS, SCENARIOS,
    V_MIN_PU, V_MAX_PU, load_network,
)

OUT = Path(__file__).resolve().parent / "results"
TOL = 1e-5


def build_case(network: str, factor: float, bess_p_active: bool):
    """Apply the same storage P schedule before any Q comparison."""
    net = load_network(network)
    net.load["p_mw"] *= factor
    net.load["q_mvar"] *= factor
    for bus, p_mw in BESS_P_MW.items():
        pp.create_sgen(net, bus=bus - 1,
                       p_mw=p_mw if bess_p_active else 0.0,
                       q_mvar=0.0, sn_mva=BESS_S_MVA[bus],
                       name=f"existing_BESS_bus_{bus}")
    return net


def _limit_violations(values, lower, upper):
    values = np.asarray(values, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return int(np.count_nonzero((values < lower - TOL) |
                                (values > upper + TOL)))


def audit_case(network: str, factor: float, bess_p_active: bool,
               enforce_generator_q: bool) -> dict:
    net = build_case(network, factor, bess_p_active)
    record = {
        "network": network,
        "load_factor": factor,
        "bess_P_mode": "scheduled_19_MW" if bess_p_active else "zero_original",
        "generator_Q_enforced": enforce_generator_q,
        "buses": len(net.bus),
        "lines": len(net.line),
        "transformers": len(net.trafo),
        "impedance_branches": len(net.impedance),
        "loads": len(net.load),
        "generator_buses_including_slack": len(net.gen) + len(net.ext_grid),
        "load_P_MW": round(float(net.load.p_mw.sum()), 6),
        "BESS_P_MW": round(float(net.sgen.p_mw.sum()), 6),
        "line_ratings_placeholder_count": int((net.line.max_i_ka >= 1e3).sum()),
    }
    try:
        pp.runpp(net, algorithm="nr", numba=False, enforce_q_lims=enforce_generator_q,
                 max_iteration=60, tolerance_mva=1e-8)
    except Exception as exc:
        record.update(converged=False, status="POWER_FLOW_FAILED", error=str(exc))
        return record

    volt = net.res_bus.vm_pu
    line_loss = float(net.res_line.pl_mw.sum())
    trafo_loss = float(net.res_trafo.pl_mw.sum())
    impedance_loss = float(net.res_impedance.pl_mw.sum())
    q_gen_vio = _limit_violations(net.res_gen.q_mvar, net.gen.min_q_mvar,
                                  net.gen.max_q_mvar)
    p_ext_vio = _limit_violations(net.res_ext_grid.p_mw,
                                  net.ext_grid.min_p_mw, net.ext_grid.max_p_mw)
    q_ext_vio = _limit_violations(net.res_ext_grid.q_mvar,
                                  net.ext_grid.min_q_mvar, net.ext_grid.max_q_mvar)
    rated_lines = net.line.max_i_ka.between(0, 1e3, inclusive="neither")
    line_vio = int((net.res_line.loading_percent.loc[rated_lines] > 100 + TOL).sum())
    trafo_vio = int((net.res_trafo.loading_percent > 100 + TOL).sum())
    imp_vio = int(sum(max(np.hypot(res.p_from_mw, res.q_from_mvar),
                              np.hypot(res.p_to_mw, res.q_to_mvar)) >
                      float(net.impedance.at[idx, "sn_mva"]) * (1 + TOL)
                      for idx, res in net.res_impedance.iterrows()))
    v_low = int((volt < V_MIN_PU - TOL).sum())
    v_high = int((volt > V_MAX_PU + TOL).sum())
    violations = (q_gen_vio + p_ext_vio + q_ext_vio + line_vio + trafo_vio + imp_vio
                  + v_low + v_high)
    missing_ratings = bool(record["line_ratings_placeholder_count"])
    status = ("LIMIT_VIOLATIONS" if violations else
              "THERMAL_RATINGS_UNVERIFIED" if missing_ratings else
              "SCREENED_FEASIBLE")

    record.update(
        converged=True, status=status,
        v_min_pu=round(float(volt.min()), 6),
        v_max_pu=round(float(volt.max()), 6),
        v_below_limit=v_low, v_above_limit=v_high,
        line_loss_MW=round(line_loss, 6),
        transformer_loss_MW=round(trafo_loss, 6),
        impedance_loss_MW=round(impedance_loss, 6),
        all_branch_loss_MW=round(line_loss + trafo_loss + impedance_loss, 6),
        max_rated_line_loading_pct=(round(float(net.res_line.loading_percent
                                          .loc[rated_lines].max()), 3)
                                    if rated_lines.any() else None),
        max_transformer_loading_pct=(round(float(net.res_trafo.loading_percent.max()), 3)
                                     if len(net.trafo) else None),
        line_overloads=line_vio, transformer_overloads=trafo_vio,
        impedance_overloads_postcheck=imp_vio,
        generator_Q_violations=q_gen_vio,
        slack_P_violations=p_ext_vio, slack_Q_violations=q_ext_vio,
        slack_P_MW=round(float(net.res_ext_grid.p_mw.sum()), 6),
        slack_Q_MVAr=round(float(net.res_ext_grid.q_mvar.sum()), 6),
    )
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [audit_case(net, factor, p_mode, enforce)
            for net in NETWORKS
            for factor in LOAD_FACTORS
            for p_mode in (False, True)
            for enforce in (False, True)]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stage1_network_audit.csv", index=False)
    scenarios = pd.DataFrame([
        {"scenario": name, "load_factor": fact,
         "BESS_P_MW_all_scenarios": sum(BESS_P_MW.values()),
         "STATCOM_Q_enabled": has_statcom, "BESS_Q_enabled": has_bess,
         "note": "Existing BESS P stays fixed; a separate study would compare investments."}
        for name, (fact, has_statcom, has_bess) in SCENARIOS.items()
    ])
    scenarios.to_csv(OUT / "stage1_scenarios.csv", index=False)
    metadata = {
        "pandapower": pp.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "network_selection": "Three distinct 30-bus variants audited; never combine numerical results",
        "scope": "AC load-flow screening, no OPF or claim of feasible optimization",
    }
    (OUT / "stage1_versions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(table[["network", "load_factor", "bess_P_mode", "generator_Q_enforced",
                 "v_min_pu", "v_max_pu", "all_branch_loss_MW", "line_overloads",
                 "generator_Q_violations", "slack_P_violations",
                 "slack_Q_violations", "status"]].to_string(index=False))
    print(f"\nStage 1 audit saved in {OUT}")


if __name__ == "__main__":
    main()
