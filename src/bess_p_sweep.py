"""Extension (stage 6): reactive value of BESS vs its active-power set-point.
PGLib IEEE 30 v23.07, nominal demand. For each BESS P scale k the S2 generator
reference is re-optimised (as in stage 2), then frozen for S2/S4 comparison.
Inverter circle Q_max = sqrt(S^2 - P^2). Co-located STATCOM control C keeps the
k=1 individual bounds (P-independent), the BESS follows the circle."""
import numpy as np, pandas as pd
import ac_opf_screen as A
from study_config import BESS_P_MW
base = dict(BESS_P_MW); rows=[]
for k in (0.0,0.25,0.5,0.75,1.0):
    for b in base: BESS_P_MW[b]=base[b]*k
    ref,rnet = A.run_case("pglib_ieee30_v2307",1.0,"S2",None)
    qhead = float(sum(np.sqrt(A.BESS_S_MVA[b]**2-BESS_P_MW[b]**2) for b in base))
    if rnet is None or ref["status"] not in ("SCREENED_FEASIBLE","THERMAL_RATINGS_UNVERIFIED"):
        rows.append(dict(k=k,P_total=sum(BESS_P_MW.values()),Q_headroom=qhead,scenario="S2",status=ref["status"])); print(rows[-1],flush=True); continue
    fp = rnet.res_gen.p_mw.to_numpy(float).copy()
    for sc in ("S2","S4"):
        r,net = A.run_case("pglib_ieee30_v2307",1.0,sc,fp)
        rows.append(dict(k=k,P_total=sum(BESS_P_MW.values()),Q_headroom=round(qhead,3),scenario=sc,
            status=r["status"],loss=r.get("all_branch_loss_MW"),vmin=r.get("v_min_pu"),slackP=r.get("slack_P_MW"),issues=r.get("limit_issues")))
        print(rows[-1],flush=True)
for b in base: BESS_P_MW[b]=base[b]
pd.DataFrame(rows).to_csv(A.OUT/"stage6_bess_p_sweep.csv",index=False)
