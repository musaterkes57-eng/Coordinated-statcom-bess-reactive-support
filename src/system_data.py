"""
system_data.py
--------------
IEEE 30-bus system parameters and STATCOM/BESS device definitions.

Network reference:
  IEEE 30-Bus Test System (standard benchmark).
  Data source: pandapower case30(), which matches the standard IEEE
  test case from: http://www.ee.washington.edu/research/pstca/pf30/

STATCOM model:
  Modelled as a controllable reactive power injector (shunt element).
  Q_STATCOM in [Q_min, Q_max] is a continuous decision variable in OPF.
  No active power consumption (ideal VSC assumption, P_losses neglected
  at planning level -- standard practice in steady-state OPF studies).
  Reference: Hingorani & Gyugyi (2000), "Understanding FACTS", IEEE Press
             Acha et al. (2004), "FACTS: Modelling and Simulation", Wiley

BESS reactive capability:
  IEEE 1547-2018 (Category B): BESS inverter can provide reactive power
  up to rated apparent power constraint: Q_BESS^2 + P_BESS^2 <= S_rated^2
  For planning-level OPF: modelled as Q_BESS in [-Q_rated, +Q_rated]
  with |Q_BESS| <= sqrt(S_rated^2 - P_BESS^2) enforced via gen limits.
  Reference: IEEE Std 1547-2018, Section 6.4

Voltage Stability Index (L-index):
  L_j = |1 + sum_i(F_ji * V_i/V_j)|  for all load buses j
  L_j in [0, 1]: L_j -> 0 stable, L_j -> 1 voltage collapse
  System VSI = max(L_j) over all load buses
  Reference: Kessel & Glavitsch (1986), IEEE Trans. Power Delivery 1(3)

  Note: Full L-index requires the [F_LG] submatrix of the Y-bus inverse.
  Here computed via the load-flow Jacobian sensitivity (standard approach
  for OPF-embedded stability assessment).
  Simplified form used: L_j = |1 - V_j_no_load / V_j_loaded|
  This approximation is valid for comparative studies.
  Reference: Chakravorty & Das (2001), Elec. Power Syst. Research 56(2)

Scenarios:
  S0: Base case (no STATCOM, no BESS)
  S1: Heavy load (+40% load scaling -- voltage stress scenario)
  S2: STATCOM only (OPF optimises Q_STATCOM at candidate buses)
  S3: BESS reactive support only (Q_BESS at DG buses)
  S4: Coordinated STATCOM + BESS (joint OPF -- main contribution)
"""

import numpy as np

# ---------------------------------------------------------------------------
# Voltage limits (EN 50160 / IEC 60038 / IEEE Std 141)
# ---------------------------------------------------------------------------
V_MIN_PU  = 0.95    # Lower limit
V_MAX_PU  = 1.05    # Upper limit (tightened from OPF default 1.06)
V_NOM_PU  = 1.00

# ---------------------------------------------------------------------------
# STATCOM candidate buses
# Selection rationale: buses with lowest base-case voltage
# (buses 8, 18, 19, 25, 29, 30 from power flow results)
# Maximum 3 STATCOMs installed (practical cost constraint)
# ---------------------------------------------------------------------------
STATCOM_CANDIDATES = [8, 18, 19, 25, 29, 30]
N_STATCOM_MAX      = 3

# STATCOM rating per unit [MVAr]
# Typical distribution-level STATCOM: 10-50 MVAr
# Reference: Gyugyi (1994), IEEE Trans. Power Delivery
STATCOM_Q_MAX_MVAR =  20.0   # Capacitive (inject Q)
STATCOM_Q_MIN_MVAR = -15.0   # Inductive  (absorb Q)

# STATCOM investment cost (for multi-scenario comparison)
STATCOM_COST_EUR_PER_MVAR = 50_000   # Typical utility-scale STATCOM cost
                                      # Reference: CIGRE TB 504 (2012)

# ---------------------------------------------------------------------------
# BESS parameters (reactive capability per IEEE 1547-2018)
# ---------------------------------------------------------------------------
BESS_BUSES     = [2, 22, 26]     # DG interconnection buses
BESS_P_MW      = {2: 5.0, 22: 8.0, 26: 6.0}   # Active power output [MW]
BESS_S_MVA     = {2: 6.0, 22: 10.0, 26: 7.5}  # Apparent power rating [MVA]
# Max reactive = sqrt(S^2 - P^2)
BESS_Q_MAX_MVAR = {b: float(np.sqrt(BESS_S_MVA[b]**2 - BESS_P_MW[b]**2))
                   for b in BESS_BUSES}

# ---------------------------------------------------------------------------
# Load scaling factors for stress scenarios
# ---------------------------------------------------------------------------
LOAD_SCALES = {
    "base":  1.00,   # Normal operating condition
    "heavy": 1.40,   # Heavy load -- voltage stress (primary stress scenario)
    "peak":  1.20,   # Intermediate
}

# ---------------------------------------------------------------------------
# OPF objective weights (multi-objective: loss + voltage deviation)
# ---------------------------------------------------------------------------
W_LOSS    = 0.60   # Active power loss weight
W_VOLTAGE = 0.40   # Voltage deviation weight (from nominal 1.0 pu)

# ---------------------------------------------------------------------------
# L-index threshold (system stability margin)
# Reference: Moghavvemi & Omar (1998) -- L > 0.5 indicates high risk
# ---------------------------------------------------------------------------
L_INDEX_WARNING   = 0.50   # Warning threshold
L_INDEX_CRITICAL  = 0.80   # Near-collapse threshold
