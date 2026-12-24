"""Structural and simulation diagnostics; exact aggregation validation.

The original labeled and count-state solvers remain unchanged. This module
consolidates the previously separate diagnostic and validation utilities.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import MDP_stationary_benchmark as micro
from MDP_aggregated_benchmark import (
    Config, AggregatedMDP, ADMISSION_RULES, ARRIVAL_TOL,
    deterministic, policy_kernel, policy_value,
)

# Structural diagnostics (Sections 6.1--6.4 and heterogeneous robustness).
def tie_diagnostics(model: AggregatedMDP, lam: float) -> dict:
    """Stationary disagreement decomposition and the two JSQ tie variants."""
    rec, detail = model.solve(lam, include_states=True)
    rho = detail.stationary_mass_jsq.to_numpy()
    loss = detail.jsq_arrival_regret.to_numpy()
    tie = model.occupancy[:, 0] == model.occupancy[:, 1]
    disagree = loss > ARRIVAL_TOL
    P, g, nu = model.uniformize(lam)
    beta = nu / (nu + model.cfg.alpha)
    costs = g / (nu + model.cfg.alpha)
    # Candidate set for the randomized JSQ tie-breaker: feasible shortest VMs.
    ranks = np.where(model.feasible, model.occupancy.T, np.inf)
    shortest = ranks == ranks.min(axis=0)
    random_tie = shortest / shortest.sum(axis=0)
    direct_tie = np.where(tie, model.direct_jsq, model.jsq)
    def gap(probs):
        v = policy_value(policy_kernel(P, probs), (probs*costs).sum(axis=0), beta)
        best = detail.V_star.iloc[model.empty]
        return 100*max(0.0, v[model.empty]-best)/best
    return {
        "admission": model.cfg.admission, "K": model.cfg.containers[0],
        "lambda": lam, "equal_occupancy_disagreement_pct": 100*(rho @ (disagree & tie)),
        "unequal_occupancy_disagreement_pct": 100*(rho @ (disagree & ~tie)),
        "strict_disagreement_pct": 100*rec["strict_disagreement_probability"],
        "JSQ_gap_pct": rec["discounted_jsq_gap_pct_from_empty"],
        "random_tie_gap_pct": gap(random_tie),
        "direct_start_on_ties_gap_pct": gap(deterministic(direct_tie, model.N)),
        "DS_JSQ_gap_pct": rec["discounted_direct_start_jsq_gap_pct_from_empty"],
    }


def projected_tests(model: AggregatedMDP, detail: pd.DataFrame, weighting: str) -> dict:
    """Average V* by sorted VM occupancy, then test every eligible pair."""
    sorted_occupancy = np.sort(model.occupancy, axis=1)
    values = detail.V_star.to_numpy()
    if weighting == "labeled":
        weights = model.labeled_weights
    elif weighting == "count":
        weights = np.ones(model.M)
    else:
        raise ValueError(weighting)
    groups = {}
    for split in np.unique(sorted_occupancy, axis=0):
        mask = np.all(sorted_occupancy == split, axis=1)
        groups[tuple(split)] = np.average(values[mask], weights=weights[mask])
    m_total = m_bad = sc_total = sc_bad = 0
    for x, y in combinations(sorted(groups), 2):
        if sum(x) != sum(y):
            if sum(x) > sum(y):
                x, y = y, x
            m_total += 1
            m_bad += groups[x] > groups[y] + ARRIVAL_TOL
        elif (x[1]-x[0]) != (y[1]-y[0]):
            if (x[1]-x[0]) > (y[1]-y[0]):
                x, y = y, x
            sc_total += 1
            sc_bad += groups[x] > groups[y] + ARRIVAL_TOL
    total = model.total
    adjacent_comparisons = adjacent_violations = 0
    for z in range(int(total.max())):
        lower, higher = values[total == z], values[total == z+1]
        if len(lower) and len(higher):
            adjacent_comparisons += 1
            adjacent_violations += lower.max() > higher.min() + ARRIVAL_TOL
    return dict(monotonicity_comparisons=m_total, monotonicity_violations=m_bad,
                schur_comparisons=sc_total, schur_violations=sc_bad,
                adjacent_level_checks=adjacent_comparisons,
                adjacent_level_violations=adjacent_violations,
                Vbar_1_1=groups[(1, 1)], Vbar_0_2=groups[(0, 2)])


def projection_reversals(model: AggregatedMDP, detail: pd.DataFrame,
                         weighting: str) -> list[dict]:
    """Sign reversals of the projected advantage at unequal VM occupancies."""
    weights = model.labeled_weights if weighting == "labeled" else np.ones(model.M)
    u = model.total
    v = model.occupancy[:, 0]-model.occupancy[:, 1]
    a = detail.arrival_adv_1_vs_2.to_numpy()
    out = []
    for s, delta in np.unique(np.column_stack((u, v)), axis=0):
        idx = (u == s) & (v == delta)
        mean = np.average(a[idx], weights=weights[idx])
        out.append(dict(K=model.cfg.containers[0], weighting=weighting, lambda_=8,
                        S_tot=s, delta=delta, mean_advantage=mean,
                        reversal=bool(delta != 0 and mean*delta < 0
                                      and abs(mean) > ARRIVAL_TOL)))
    return out


def write_diagnostics(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    ties, projection, map_rows = [], [], []
    for k in (2, 4):
        for admission in ADMISSION_RULES:
            model = AggregatedMDP(Config(containers=(k,k), admission=admission))
            for lam in range(1,11):
                _, detail = model.solve(lam, include_states=True)
                ties.append(tie_diagnostics(model, lam))
                for w in ("labeled", "count"):
                    projection.append(dict(K=k, admission=admission, lambda_=lam,
                                           weighting=w, **projected_tests(model, detail, w)))
                    if lam == 8 and admission == "buffer-first":
                        map_rows.extend(projection_reversals(model, detail, w))

    tie = pd.DataFrame(ties)
    tie.to_csv(output/"tie_breaking_diagnostics.csv", index=False)
    projected = pd.DataFrame(projection)
    projected.to_csv(output/"projection_diagnostics_by_lambda.csv", index=False)
    sumcols = ["monotonicity_comparisons", "monotonicity_violations",
               "schur_comparisons", "schur_violations",
               "adjacent_level_checks", "adjacent_level_violations"]
    counts = projected.groupby(["K","admission","weighting"])[sumcols].sum().reset_index()
    counts.to_csv(output/"projection_diagnostic_counts.csv", index=False)
    pd.DataFrame(map_rows).rename(columns={"lambda_":"lambda"}).to_csv(
        output/"projected_advantage_bins.csv", index=False)

    # Promotion sensitivity at a fixed composition: (q1,n1,q2,n2)=(1,3,0,1).
    case = []
    for mu in (1., 2.):
        model = AggregatedMDP(Config(promotion=(mu,mu), admission="buffer-first"))
        _, detail = model.solve(8, include_states=True)
        row = detail.iloc[model.index[(1,3,0,1)]]
        case.append(dict(promotion_rate=mu, K=4, lambda_=8, q1=1, n1=3, q2=0, n2=1,
                         A=row.arrival_adv_1_vs_2, preferred_VM=row.opt_action))
    pd.DataFrame(case).rename(columns={"lambda_":"lambda"}).to_csv(
        output/"promotion_routing_example.csv", index=False)

    # Original and swapped service-rate assignments, all three admission rules.
    hetero = []
    for rates in ((1.,1.5), (1.5,1.)):
        for admission in ADMISSION_RULES:
            model = AggregatedMDP(Config(service=rates, admission=admission))
            for lam in (5,10):
                hetero.append(model.solve(lam))
    pd.DataFrame(hetero).to_csv(output/"heterogeneous_tie_breaking.csv", index=False)
    print("Structural diagnostics generated for 60 reference configurations.")
    # The reported counts and example are independently recomputed, not hardcoded
    # into the tests. Check the manuscript's reported results to catch regressions.
    actual = {(int(r.K),r.admission,r.weighting):
              (int(r.monotonicity_comparisons),int(r.monotonicity_violations),
               int(r.schur_comparisons),int(r.schur_violations))
              for r in counts.itertuples(index=False)}
    expected_schur = {
        (2,"buffer-first","labeled"):0,(4,"buffer-first","labeled"):14,
        (2,"container-first","labeled"):10,(4,"container-first","labeled"):69,
        (2,"work-conserving","labeled"):0,(4,"work-conserving","labeled"):0,
        (2,"buffer-first","count"):10,(4,"buffer-first","count"):61,
        (2,"container-first","count"):10,(4,"container-first","count"):40,
        (2,"work-conserving","count"):0,(4,"work-conserving","count"):0,
    }
    for key, sc in expected_schur.items():
        k=key[0]
        assert actual[key]==(420 if k==2 else 1970,0,30 if k==2 else 130,sc), (key,actual[key])
    print("All projected monotonicity and Schur-convexity counts match.")
    print(tie[(tie.K==4)&(tie["lambda"]==4)].to_string(index=False))
    print(pd.DataFrame(case).to_string(index=False))


# Stationary simulation cross-check.
def cross_check(output: Path, seed: int = 0, duration: float = 60000,
                burn_in: float = 5000) -> pd.DataFrame:
    if not 0 <= burn_in < duration or seed < 0:
        raise ValueError("Require 0 <= burn-in < duration and nonnegative seed.")
    rows = []
    k, lam = 4, 4
    for admission in micro.ADMISSION_RULES:
        states, index = micro.generate_states(2, k, 1, 1, admission)
        P, g, blocked, nu = micro.build_transitions(
            states, index, lam, k, 1., 1., admission, 10.)
        jsq = np.array([1 if sum(s[:k+1]) <= sum(s[k+1:]) else 2
                        for s in states])
        opt, _, _ = micro.policy_iteration(P, g, nu, .75, jsq)
        for name, actions in (("jsq", jsq), ("mdp", opt)):
            _, exact = micro.evaluate_policy(
                P, g, blocked, np.array([sum(s) for s in states]),
                micro.deterministic_policy(actions))
            sim_block, sim_occupancy = micro.simulate_performance(
                lam, dict(zip(states, actions)), k, 1., 1.,
                admission, seed, duration, burn_in)
            rows.append(dict(admission=admission, policy=name, K=k,
                             arrival_rate=lam, seed=seed, duration=duration,
                             burn_in=burn_in,
                             exact_blocking=exact["blocking_prob"],
                             simulated_blocking=sim_block,
                             blocking_error_percentage_points=100*abs(
                                 sim_block-exact["blocking_prob"]),
                             exact_occupancy=exact["avg_queue_length"],
                             simulated_occupancy=sim_occupancy,
                             occupancy_abs_error=abs(
                                 sim_occupancy-exact["avg_queue_length"])))
            print(f"{admission}, {name}: simulated {sim_block:.6f}, "
                  f"{sim_occupancy:.6f}", flush=True)
    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print("Maximum absolute errors: blocking "
          f"{df.blocking_error_percentage_points.max():.6f} percentage points; "
          f"occupancy {df.occupancy_abs_error.max():.6f} jobs.")
    return df


# Exact aggregation and reference benchmark validation.
def check_lumping(original):
    max_transition_error, max_cost_error, max_value_error, max_q_error = [0.0]*4
    checked = 0
    for K in (2,4):
        for admission in ADMISSION_RULES:
            cfg = Config(containers=(K, K), admission=admission)
            model = AggregatedMDP(cfg)
            micro, micro_idx = original.generate_states(2,K,1,1,admission)
            # Z[x,y]=1 exactly when microstate x has aggregate state y.
            mapping = [model.index[(s[0],sum(s[1:K+1]),s[K+1],sum(s[K+2:]))]
                       for s in micro]
            Z = csr_matrix((np.ones(len(micro)), (np.arange(len(micro)),mapping)),
                           shape=(len(micro),model.M))
            for lam in (1,4,8,10):
                P0,g0,b0,nu0 = original.build_transitions(micro,micro_idx,lam,K,1,1,
                                                          admission,10)
                P1,g1,nu1 = model.uniformize(lam)
                np.testing.assert_allclose(nu0,nu1,atol=1e-12,rtol=0)
                for a in range(2):
                    delta = P0[a]@Z - Z@P1[a]
                    err = np.max(np.abs(delta.data),initial=0)
                    assert err < 1e-12
                    max_transition_error = max(max_transition_error,float(err))
                cost_err = np.max(np.abs(g0-g1[:,mapping]))
                assert cost_err < 1e-12 and np.array_equal(b0,model.blocked[:,mapping])
                max_cost_error = max(max_cost_error,float(cost_err))
                jsq = np.array([1 if sum(s[:K+1])<=sum(s[K+1:]) else 2 for s in micro])
                _,V0,Q0 = original.policy_iteration(P0,g0,nu0,.75,jsq)
                _,detail = model.solve(lam,include_states=True)
                v_err = np.max(np.abs(V0-detail.V_star.to_numpy()[mapping]))
                Q1 = detail[["Q1","Q2"]].to_numpy().T
                q_err = np.max(np.abs(Q0-Q1[:,mapping]))
                assert v_err < 1e-8 and q_err < 1e-8
                max_value_error = max(max_value_error,float(v_err))
                max_q_error = max(max_q_error,float(q_err))
                checked += 1
    print(f"Lumpability verified for all microstates/actions in {checked} configurations.")
    print(f"max |P_labeled Z - Z P_agg|={max_transition_error:.3g}, "
          f"max cost error={max_cost_error:.3g}, max |V_labeled-ZV_agg|={max_value_error:.3g}, "
          f"max Q error={max_q_error:.3g}")
    return checked

def check_reference(path):
    ref = pd.read_csv(path)
    params = ["K","lambda","admission","promotion_rate","service_rate",
              "block_cost","discount_rate"]
    fields = [c for c in ref.columns if c not in params+["experiment"]]
    discrepancies = {c:0. for c in fields}
    for r in ref.itertuples(index=False,name=None):
        row=dict(zip(ref.columns,r))
        k=int(row["K"])
        cfg=Config(containers=(k,k),
                   promotion=(row["promotion_rate"],)*2,service=(row["service_rate"],)*2,
                   admission=row["admission"],alpha=row["discount_rate"],
                   block_cost=row["block_cost"])
        actual=AggregatedMDP(cfg).solve(row["lambda"])
        for field in fields:
            err=abs(actual[field]-row[field])
            discrepancies[field]=max(discrepancies[field],float(err))
            if not np.isclose(actual[field],row[field],atol=1e-8,rtol=1e-9):
                raise AssertionError(f"{row['experiment']}, K={k}, lambda={row['lambda']}, "
                                     f"{row['admission']}: {field} "
                                     f"actual={actual[field]} reference={row[field]}")
    print(f"Reproduced {len(ref)} saved configurations across {len(fields)} metrics.")
    print(f"Largest absolute difference={max(discrepancies.values()):.3g}")
    return discrepancies
