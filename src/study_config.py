"""Stage 1: explicit source data and like-for-like scenario assumptions.

No result in this module should be presented as a validated OPF solution.
The two pandapower networks are DISTINCT data sets; do not combine their
element counts, numerical outputs, or claims of feasibility.
"""

NETWORKS = ("case30", "case_ieee30", "pglib_ieee30_v2307")
LOAD_FACTORS = (1.00, 1.40)


def load_network(network: str):
    """Keep the three different 30-bus data sources unambiguously separate."""
    if network not in NETWORKS:
        raise ValueError(f"Unknown benchmark: {network}")
    if network == "pglib_ieee30_v2307":
        from pathlib import Path
        from pandapower.converter.matpower import from_mpc
        case = Path(__file__).resolve().parent / "benchmarks" / "pglib_opf_case30_ieee.m"
        return from_mpc(str(case), f_hz=60)
    import pandapower.networks as pn
    return getattr(pn, network)()

# Existing BESS units: their active-power schedule is the same in S0--S4.
# Q = 0 in S0/S1 and when reactive support is switched off.  This convention
# separates the marginal value of BESS reactive control from the value of P.
BESS_P_MW = {2: 5.0, 22: 8.0, 26: 6.0}
BESS_S_MVA = {2: 6.0, 22: 10.0, 26: 7.5}

V_MIN_PU, V_MAX_PU = 0.95, 1.05  # Study limits; NOT a certification claim.

SCENARIOS = {
    "S0": (1.00, False, False),  # existing BESS P, both Q controls off
    "S1": (1.40, False, False),
    "S2": (1.40, True, False),
    "S3": (1.40, False, True),
    "S4": (1.40, True, True),
}
