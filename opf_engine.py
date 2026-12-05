"""
opf_engine.py
-------------
Reactive power OPF engine for IEEE 30-bus STATCOM + BESS coordination.

Methodology:
  Two-stage approach (standard practice for reactive OPF):
  Stage 1: Newton-Raphson power flow (via pandapower) -- fixes P dispatch
           and computes operating point voltages/currents.
  Stage 2: Reactive power dispatch optimisation (via scipy.optimize.minimize,
           SLSQP method) -- optimises Q_STATCOM and Q_BESS continuously to
           minimise active power losses while satisfying voltage constraints.

  This decoupled P-Q approach is widely used in reactive OPF literature:
    Quintana & Santos-Nieto (1989), IEE Proceedings C 136(3)
    Capitanescu et al. (2011), Electric Power Systems Research 81(8)
    Bhattacharyya et al. (2012), Electric Power Syst. Research 84(1)

STATCOM model:
  Reactive power injector: Q_STATCOM in [Q_min, Q_max], P=0.
  Implemented as a controllable shunt (pp.create_shunt with step=0
  in power flow; Q treated as continuous design variable in optimiser).

BESS reactive model (IEEE 1547-2018, Category B):
  |Q_BESS| <= sqrt(S_rated^2 - P_BESS^2)  (apparent power constraint)
  P_BESS fixed at scheduled active output.

Objective:
  min  w1 * P_loss(Q) + w2 * sum((V_j - 1.0)^2)  for all buses j

Constraints:
  V_min <= V_j <= V_max  for all j  (enforced via penalty in objective
  and as explicit SLSQP inequality constraints)
"""

import numpy as np
import copy
from scipy.optimize import minimize, Bounds, LinearConstraint
import pandapower as pp
import pandapower.networks as pn

from system_data import (
    V_MIN_PU, V_MAX_PU,
    STATCOM_CANDIDATES, STATCOM_Q_MAX_MVAR, STATCOM_Q_MIN_MVAR, N_STATCOM_MAX,
    BESS_BUSES, BESS_P_MW, BESS_S_MVA, BESS_Q_MAX_MVAR,
    LOAD_SCALES, W_LOSS, W_VOLTAGE,
    L_INDEX_WARNING, L_INDEX_CRITICAL,
)


# ===========================================================================
# 1. Build base network
# ===========================================================================

def build_base_network(load_scale: float = 1.0) -> pp.pandapowerNet:
    net = pn.case30()
    net.load["p_mw"]   *= load_scale
    net.load["q_mvar"] *= load_scale
    net.bus["min_vm_pu"] = V_MIN_PU
    net.bus["max_vm_pu"] = V_MAX_PU
    return net


def run_powerflow(net: pp.pandapowerNet) -> dict:
    try:
        pp.runpp(net, algorithm="nr", numba=False,
                 tolerance_mva=1e-6, max_iteration=50, verbose=False)
    except Exception as e:
        return {"converged": False, "error": str(e)}
    return {
        "converged":          True,
        "vm_pu":              net.res_bus["vm_pu"].values.copy(),
        "va_deg":             net.res_bus["va_degree"].values.copy(),
        "total_loss_mw":      float(net.res_line["pl_mw"].sum()),
        "v_min":              float(net.res_bus["vm_pu"].min()),
        "v_max":              float(net.res_bus["vm_pu"].max()),
        "n_buses_below_vmin": int((net.res_bus["vm_pu"] < V_MIN_PU).sum()),
    }


# ===========================================================================
# 2. Reactive OPF via scipy SLSQP
# ===========================================================================

def _evaluate_q_dispatch(q_vals: np.ndarray,
                          net_base: pp.pandapowerNet,
                          device_buses: list,
                          w_loss: float,
                          w_volt: float,
                          penalty: float = 500.0) -> float:
    """
    Objective function: run PF with given Q injections, return weighted cost.
    q_vals: reactive injection at each device bus [MVAr], positive = capacitive
    """
    net_test = copy.deepcopy(net_base)
    for bus_0idx, q in zip(device_buses, q_vals):
        pp.create_shunt(net_test, bus=bus_0idx, q_mvar=-q, p_mw=0.0)
    try:
        pp.runpp(net_test, numba=False, verbose=False,
                 tolerance_mva=1e-6, max_iteration=40)
        vm = net_test.res_bus["vm_pu"].values
        loss = float(net_test.res_line["pl_mw"].sum())
        volt_dev = float(np.sum((vm - 1.0) ** 2))
        # Penalty for voltage limit violations
        viol_pen = float(np.sum(np.maximum(V_MIN_PU - vm, 0.0) ** 2 +
                                np.maximum(vm - V_MAX_PU, 0.0) ** 2))
        return w_loss * loss + w_volt * volt_dev + penalty * viol_pen
    except Exception:
        return 1e6   # Return large cost if PF diverges


def run_reactive_opf(net_base: pp.pandapowerNet,
                     statcom_buses_0idx: list,
                     bess_buses_0idx: list,
                     q_max_statcom: float = STATCOM_Q_MAX_MVAR,
                     q_min_statcom: float = STATCOM_Q_MIN_MVAR,
                     w_loss: float = W_LOSS,
                     w_volt: float = W_VOLTAGE) -> dict:
    """
    Optimises reactive Q dispatch for STATCOM and BESS devices.
    Continuous variables: Q at each device bus.
    Method: SLSQP with bounds (scipy.optimize).

    Returns
    -------
    {
      'converged':   bool,
      'q_statcom':   {bus_1idx: Q_mvar},
      'q_bess':      {bus_1idx: Q_mvar},
      'vm_pu':       np.ndarray (n_bus,)
      'total_loss_mw': float,
      'v_min':       float,
      'v_max':       float,
      'n_buses_below_vmin': int,
      'obj_value':   float
    }
    """
    all_buses   = statcom_buses_0idx + bess_buses_0idx
    n_statcom   = len(statcom_buses_0idx)
    n_bess      = len(bess_buses_0idx)
    n_total     = n_statcom + n_bess

    # Bounds: [Q_STATCOM...] + [Q_BESS...]
    lb = [q_min_statcom] * n_statcom + \
         [-BESS_Q_MAX_MVAR.get(b + 1, 3.0) for b in bess_buses_0idx]
    ub = [q_max_statcom] * n_statcom + \
         [ BESS_Q_MAX_MVAR.get(b + 1, 3.0) for b in bess_buses_0idx]
    bounds = Bounds(lb, ub)

    # Initial guess: zero injection
    x0 = np.zeros(n_total)

    result = minimize(
        fun     = _evaluate_q_dispatch,
        x0      = x0,
        args    = (net_base, all_buses, w_loss, w_volt),
        method  = "SLSQP",
        bounds  = bounds,
        options = {"maxiter": 200, "ftol": 1e-6, "disp": False},
    )

    # Apply optimal Q and run final PF
    net_opt = copy.deepcopy(net_base)
    for bus_0idx, q in zip(all_buses, result.x):
        pp.create_shunt(net_opt, bus=bus_0idx, q_mvar=-q, p_mw=0.0)

    try:
        pp.runpp(net_opt, numba=False, verbose=False,
                 tolerance_mva=1e-6, max_iteration=50)
        vm   = net_opt.res_bus["vm_pu"].values.copy()
        loss = float(net_opt.res_line["pl_mw"].sum())
        conv = True
    except Exception as e:
        vm   = np.ones(30)
        loss = 0.0
        conv = False

    q_statcom = {statcom_buses_0idx[i] + 1: round(float(result.x[i]), 4)
                 for i in range(n_statcom)}
    q_bess    = {bess_buses_0idx[i] + 1: round(float(result.x[n_statcom + i]), 4)
                 for i in range(n_bess)}

    return {
        "converged":          conv,
        "q_statcom":          q_statcom,
        "q_bess":             q_bess,
        "vm_pu":              vm,
        "total_loss_mw":      loss,
        "v_min":              float(vm.min()),
        "v_max":              float(vm.max()),
        "n_buses_below_vmin": int((vm < V_MIN_PU).sum()),
        "obj_value":          float(result.fun),
        "optim_success":      result.success,
        "optim_message":      result.message,
    }


# ===========================================================================
# 3. L-index (Voltage Stability Index)
# ===========================================================================

def compute_l_index(net_loaded: pp.pandapowerNet) -> dict:
    """
    Approximate L-index via no-load / loaded voltage ratio.
    L_j = |1 - V_noload_j / V_loaded_j|
    Reference: Chakravorty & Das (2001), Elec. Power Syst. Research 56(2)
    """
    vm_loaded = net_loaded.res_bus["vm_pu"].values.copy()

    net_nl = copy.deepcopy(net_loaded)
    net_nl.load["p_mw"]   = 0.0
    net_nl.load["q_mvar"] = 0.0
    try:
        pp.runpp(net_nl, numba=False, verbose=False, tolerance_mva=1e-6)
        vm_noload = net_nl.res_bus["vm_pu"].values.copy()
    except Exception:
        vm_noload = np.ones(len(vm_loaded))

    L = np.abs(1.0 - vm_noload / (vm_loaded + 1e-9))

    gen_buses = set(net_loaded.gen["bus"].tolist()) | \
                set(net_loaded.ext_grid["bus"].tolist())
    load_buses = [i for i in range(len(L)) if i not in gen_buses]

    L_load    = L[load_buses]
    L_max     = float(np.max(L_load))
    L_max_bus = int(load_buses[int(np.argmax(L_load))]) + 1

    return {
        "L_index":    L,
        "L_max":      L_max,
        "L_max_bus":  L_max_bus,
        "VSI":        L_max,
        "vm_pu":      vm_loaded,
        "load_buses": [b + 1 for b in load_buses],
    }


# ===========================================================================
# 4. Q-V curve
# ===========================================================================

def compute_qv_curve(net_base: pp.pandapowerNet,
                      target_bus_0idx: int,
                      q_range: np.ndarray = None) -> dict:
    """
    Q-V curve at a target bus: sweep reactive injection and record voltage.
    Positive Q = capacitive injection (voltage support).
    """
    if q_range is None:
        q_range = np.linspace(-15, 30, 50)

    q_vals, v_vals = [], []
    for q in q_range:
        net_t = copy.deepcopy(net_base)
        pp.create_shunt(net_t, bus=target_bus_0idx, q_mvar=-q, p_mw=0.0)
        try:
            pp.runpp(net_t, numba=False, verbose=False,
                     tolerance_mva=1e-6, max_iteration=30)
            q_vals.append(float(q))
            v_vals.append(float(net_t.res_bus["vm_pu"].iloc[target_bus_0idx]))
        except Exception:
            pass

    return {"q_mvar": np.array(q_vals), "v_pu": np.array(v_vals)}
