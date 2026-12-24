"""Exact discounted CTMDP benchmark using (feeder count, busy container count).

Containers are exchangeable within each VM, but VMs keep their identities.
Requires numpy, scipy, pandas. All rates and costs use physical model time.
See --help for CLI configuration. CSV policy actions are one-based VM IDs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.sparse import coo_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import spsolve

ADMISSION_RULES = ("buffer-first", "container-first", "work-conserving")
VALUE_TOL = 1e-9
ARRIVAL_TOL = 1e-7


@dataclass(frozen=True)
class Config:
    containers: tuple[int, ...] = (4, 4)
    buffers: tuple[int, ...] = (1, 1)
    promotion: tuple[float, ...] = (1.0, 1.0)
    service: tuple[float, ...] = (1.0, 1.0)
    admission: str = "buffer-first"
    alpha: float = 0.75
    block_cost: float = 10.0
    holding_vm: float = 1.0
    holding_cont: float = 1.0

    @property
    def N(self):
        return len(self.containers)

    @property
    def state_count(self):
        if self.admission == "work-conserving":
            return prod(k + b + 1 for k, b in zip(self.containers, self.buffers))
        return prod((k + 1) * (b + 1)
                    for k, b in zip(self.containers, self.buffers))

    def __post_init__(self):
        if self.N < 1 or any(len(x) != self.N for x in
                              (self.buffers, self.promotion, self.service)):
            raise ValueError("Each VM must have one container count, buffer capacity, "
                             "promotion rate and service rate.")
        if any(not isinstance(k, (int, np.integer)) or k < 1 for k in self.containers):
            raise ValueError("Container counts must be positive integers.")
        if any(not isinstance(b, (int, np.integer)) or b < 0 for b in self.buffers):
            raise ValueError("Buffer capacities must be nonnegative integers.")
        if self.admission not in ADMISSION_RULES:
            raise ValueError("Unknown admission rule.")
        if any(not np.isfinite(x) or x <= 0 for x in
               (*self.promotion, *self.service, self.alpha)):
            raise ValueError("Rates and the discount rate must be finite and positive.")
        if any(not np.isfinite(x) or x < 0 for x in
               (self.block_cost, self.holding_vm, self.holding_cont)):
            raise ValueError("Costs must be finite and nonnegative.")


def deterministic(actions, n_actions):
    """Internal policy action indices are zero-based."""
    return np.arange(n_actions)[:, None] == actions[None, :]


def policy_kernel(matrices, probabilities):
    p = csr_matrix(matrices[0].shape)
    for matrix, weights in zip(matrices, probabilities):
        p = p + matrix.multiply(weights[:, None])
    return p.tocsr()


def policy_value(kernel, step_cost, beta):
    v = spsolve(eye(kernel.shape[0], format="csr") - beta * kernel, step_cost)
    if not np.isfinite(v).all():
        raise RuntimeError("Nonfinite discounted value.")
    return v


def policy_iteration(matrices, step_costs, beta, initial, tol=VALUE_TOL, max_iter=1000):
    n_actions, n_states = step_costs.shape
    policy = initial.copy()
    indices = np.arange(n_states)
    for iteration in range(1, max_iter + 1):
        kernel = policy_kernel(matrices, deterministic(policy, n_actions))
        value = policy_value(kernel, step_costs[policy, indices], beta)
        Q = step_costs + beta * np.vstack([p @ value for p in matrices])
        best = Q.min(axis=0)
        residual = np.max(np.abs(value - best))
        if residual <= tol:
            return policy, value, Q, iteration, float(residual)
        # Retain the current action whenever it is tied within tolerance.
        improve = Q[policy, indices] > best + tol / 2
        if not improve.any():
            raise RuntimeError(f"Policy iteration stalled; residual={residual:g}.")
        policy[improve] = Q[:, improve].argmin(axis=0)
    raise RuntimeError("Policy iteration did not converge within max_iter.")


def stationary_distribution(kernel):
    """Solve P^T rho=rho, sum rho=1; validate the residual and nonnegativity."""
    n = kernel.shape[0]
    system = (eye(n, format="csc") - kernel.T).tolil()
    # Normalization instead of fixing the empty-state probability: the latter
    # can be extremely small for heavily loaded, larger systems.
    system[0, :] = np.ones(n)
    rhs = np.zeros(n)
    rhs[0] = 1.0
    rho = spsolve(system.tocsc(), rhs)
    if not np.isfinite(rho).all() or rho.min() < -1e-10:
        raise RuntimeError("Invalid stationary distribution.")
    rho = np.maximum(rho, 0.0)
    rho /= rho.sum()
    if np.max(np.abs(kernel.T @ rho - rho)) > 1e-9:
        raise RuntimeError("Stationary residual exceeds tolerance.")
    return rho


class AggregatedMDP:
    def __init__(self, config: Config, max_states=50000):
        self.cfg = config
        self.N = config.N
        if config.state_count > max_states:
            raise ValueError(f"{config.state_count:,} states exceed limit {max_states:,}. "
                             "Exact sparse solves still scale exponentially in N.")
        local_states = [
            [(q, n) for q in range(b + 1) for n in range(k + 1)
             if config.admission != "work-conserving" or q == 0 or n == k]
            for k, b in zip(config.containers, config.buffers)
        ]
        self.states = tuple(tuple(x for pair in local for x in pair)
                            for local in product(*local_states))
        self.index = {s: i for i, s in enumerate(self.states)}
        self.empty = self.index[(0,) * (2 * self.N)]
        self.M = len(self.states)
        assert self.M == config.state_count
        sa = np.asarray(self.states, dtype=int)
        self.q, self.n = sa[:, ::2], sa[:, 1::2]
        self.occupancy = self.q + self.n
        self.total = self.occupancy.sum(axis=1)
        self.service_rate = self.n @ np.asarray(config.service)
        self.holding = (config.holding_vm * self.q.sum(axis=1) +
                        config.holding_cont * self.n.sum(axis=1))

        # Binomial multiplicities reproduce uniform averaging over the original
        # labeled container states. They are NOT used in stationary evaluation.
        k = np.asarray(config.containers)
        log_mult = (gammaln(k+1) - gammaln(self.n+1) -
                    gammaln(k-self.n+1)).sum(axis=1)
        self.labeled_weights = np.exp(log_mult-log_mult.max())
        self.labeled_weights /= self.labeled_weights.sum()

        self.arrival_successor = np.empty((self.N, self.M), dtype=int)
        self.direct = np.zeros_like(self.arrival_successor, dtype=bool)
        self.internal_rate = np.zeros(self.M)
        rows, cols, rates = [], [], []
        for idx, state in enumerate(self.states):
            for i in range(self.N):
                after, direct = self.arrival_state(state, i)
                self.arrival_successor[i, idx] = self.index[after]
                self.direct[i, idx] = direct
            for event_rate, after in self.internal_events(state):
                rows.append(idx)
                cols.append(self.index[after])
                rates.append(event_rate)
                self.internal_rate[idx] += event_rate
        self.internal = coo_matrix((rates, (rows, cols)), shape=(self.M, self.M)).tocsr()
        row = np.arange(self.M)
        self.blocked = self.arrival_successor == row
        self.forced = self.blocked.all(axis=0)
        self.feasible = ~self.blocked | self.forced[None, :]
        # With unequal capacities, exclude saturated VMs if another can admit.
        # For identical capacities this is exactly the original JSQ.
        ranks = np.where(self.feasible, self.occupancy.T, np.inf)
        self.jsq = ranks.argmin(axis=0)
        direct_ranks = np.where(self.direct, ranks, np.inf)
        self.direct_jsq = np.where(self.direct.any(axis=0),
                                   direct_ranks.argmin(axis=0), self.jsq)
        self.random_feasible = self.feasible / self.feasible.sum(axis=0)
        self.arrival_matrices = [
            csr_matrix((np.ones(self.M), (row, after)), shape=(self.M, self.M))
            for after in self.arrival_successor
        ]

    def arrival_state(self, s, i):
        """Post-arrival state and indicator of immediate container service."""
        cfg = self.cfg
        p = 2 * i
        q, n = s[p], s[p+1]
        b, k = cfg.buffers[i], cfg.containers[i]
        if cfg.admission == "buffer-first" and q < b:
            return s[:p] + (q+1, n) + s[p+2:], False
        if n < k:
            return s[:p] + (q, n+1) + s[p+2:], True
        if q < b:
            return s[:p] + (q+1, n) + s[p+2:], False
        return s, False

    def internal_events(self, s):
        cfg = self.cfg
        for i, (k, mu_p, mu_c) in enumerate(zip(cfg.containers, cfg.promotion, cfg.service)):
            p = 2 * i
            q, n = s[p], s[p+1]
            # A single feeder promotes one waiting job at rate mu_p when an
            # idle container exists (also for buffer capacities greater than 1).
            if cfg.admission != "work-conserving" and q > 0 and n < k:
                yield mu_p, s[:p] + (q-1, n+1) + s[p+2:]
            # n exchangeable busy containers, each with independent exponential
            # service, produce the same count transition at combined rate n*mu_c.
            if n > 0:
                local = (q-1, n) if cfg.admission == "work-conserving" and q > 0 else (q, n-1)
                yield n * mu_c, s[:p] + local + s[p+2:]

    def uniformize(self, arrival_rate):
        if not np.isfinite(arrival_rate) or arrival_rate <= 0:
            raise ValueError("Arrival rate must be finite and positive.")
        cfg = self.cfg
        nu = arrival_rate + sum(p + k*c for k, p, c in
                               zip(cfg.containers, cfg.promotion, cfg.service))
        dummy = nu - arrival_rate - self.internal_rate
        if dummy.min() < -1e-10:
            raise RuntimeError("Uniformization rate does not bound exit-event rates.")
        common = self.internal + diags(np.maximum(dummy, 0.0))
        matrices = [(common + arrival_rate * a) / nu for a in self.arrival_matrices]
        if any(np.max(np.abs(np.asarray(p.sum(axis=1)).ravel()-1)) > 1e-10
               for p in matrices):
            raise RuntimeError("Uniformized matrix is not stochastic.")
        cost_rates = self.holding[None, :] + arrival_rate * cfg.block_cost * self.blocked
        return matrices, cost_rates, nu

    def solve(self, arrival_rate, include_states=False):
        cfg = self.cfg
        matrices, cost_rates, nu = self.uniformize(arrival_rate)
        beta = nu / (nu + cfg.alpha)
        step_costs = cost_rates / (nu + cfg.alpha)
        opt, value, Q, iterations, residual = policy_iteration(
            matrices, step_costs, beta, self.jsq
        )
        L = cfg.block_cost * self.blocked + value[self.arrival_successor]
        if not np.allclose(L-L[:1], (Q-Q[:1])*(nu+cfg.alpha)/arrival_rate,
                           atol=1e-8, rtol=1e-10):
            raise RuntimeError("Arrival-level advantage is inconsistent with Q.")
        idx = np.arange(self.M)
        best = L.min(axis=0)
        regret = np.maximum(0.0, L[self.jsq, idx] - best)
        agree = regret <= ARRIVAL_TOL
        regret = np.where(agree, 0.0, regret)

        policies = {
            "jsq": deterministic(self.jsq, self.N),
            "mdp": deterministic(opt, self.N),
            "direct_start_jsq": deterministic(self.direct_jsq, self.N),
            "random_feasible": self.random_feasible,
        }
        scalar_or_tuple = lambda v: v[0] if all(x == v[0] for x in v) else ",".join(map(str,v))
        record = {
            "lambda": arrival_rate, "N": self.N, "K": scalar_or_tuple(cfg.containers),
            "buffer_capacity": scalar_or_tuple(cfg.buffers), "admission": cfg.admission,
            "promotion_rate": scalar_or_tuple(cfg.promotion),
            "service_rate": scalar_or_tuple(cfg.service),
            "block_cost": cfg.block_cost, "discount_rate": cfg.alpha,
            "holding_vm": cfg.holding_vm, "holding_cont": cfg.holding_cont,
            "n_states": self.M, "uniformization_rate": nu,
            "pi_iterations": iterations, "bellman_residual": residual,
        }
        stationary, values = {}, {}
        for name, probs in policies.items():
            kernel = policy_kernel(matrices, probs)
            rho = stationary_distribution(kernel)
            stationary[name] = rho
            pi_rate = (probs * cost_rates).sum(axis=0)
            vp = value if name == "mdp" else policy_value(kernel, pi_rate/(nu+cfg.alpha), beta)
            values[name] = vp
            losses = (probs*self.blocked).sum(axis=0)
            blocking = rho @ losses
            throughput = arrival_rate * (1-blocking)
            flow_error = abs(throughput - rho @ self.service_rate)
            if not np.isclose(throughput, rho @ self.service_rate, atol=1e-9, rtol=1e-9):
                raise RuntimeError(f"Flow balance failed for {name}: {flow_error:g}")
            if np.min(vp-value) < -1e-7:
                raise RuntimeError(f"Policy {name} has a smaller value than the optimum.")
            empty_gap = max(0.0, vp[self.empty]-value[self.empty])
            gap_pct = 100 * empty_gap/value[self.empty] if value[self.empty] > 0 else np.nan
            metrics = {
                "blocking_prob": blocking,
                "avg_queue_length": rho @ self.total,
                "average_cost_rate": rho @ pi_rate,
                "avoidable_blocking_prob": rho @ (losses * ~self.forced),
                "discounted_cost_empty": vp[self.empty],
                "max_abs_discounted_value_difference": np.max(np.abs(vp-value)),
                "mean_sojourn_time": (rho @ self.total)/throughput if throughput > 0 else np.nan,
                "flow_balance_error": flow_error,
            }
            record.update({f"{k}_{name}": float(v) for k, v in metrics.items()})
            record[f"discounted_{name}_gap_pct_from_empty"] = float(gap_pct)

        rho = stationary["jsq"]
        record.update(
            A_lambda=float(self.labeled_weights @ agree),
            uniform_aggregated_state_agreement=float(agree.mean()),
            stationary_agreement=float(rho @ agree),
            strict_disagreement_probability=float(rho @ ~agree),
            mean_discounted_one_decision_loss_per_arrival=float(rho @ regret),
            forced_blocking_probability=float(rho @ self.forced),
        )
        if not include_states:
            return record
        detail = {
            "lambda": np.full(self.M, arrival_rate), "V_star": value,
            "opt_action": opt+1, "jsq_action": self.jsq+1,
            "direct_start_jsq_action": self.direct_jsq+1,
            "S_tot": self.total, "jsq_agree": agree,
            "jsq_arrival_regret": regret, "forced_blocking": self.forced,
        }
        for i in range(self.N):
            v = i+1
            detail.update({f"q{v}_vm": self.q[:,i], f"busy{v}": self.n[:,i],
                           f"total{v}": self.occupancy[:,i], f"L{v}": L[i],
                           f"Q{v}": Q[i]})
        for name in policies:
            detail[f"stationary_mass_{name}"] = stationary[name]
            detail[f"V_{name}"] = values[name]
        if self.N == 2:
            detail["arrival_adv_1_vs_2"] = L[0]-L[1]
            detail["adv_1_vs_2"] = Q[0]-Q[1]
        return record, pd.DataFrame(detail)


def expand(values, n, name):
    if len(values) == 1:
        return tuple(values)*n
    if len(values) != n:
        raise ValueError(f"{name} requires one common value or {n} VM-specific values.")
    return tuple(values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vms", "--N", type=int, default=2)
    p.add_argument("--containers", "--K", type=int, nargs="+", default=[4])
    p.add_argument("--buffer-capacity", type=int, nargs="+", default=[1])
    p.add_argument("--promotion-rate", type=float, nargs="+", default=[1.0])
    p.add_argument("--service-rate", type=float, nargs="+", default=[1.0])
    p.add_argument("--admission", choices=ADMISSION_RULES, default="buffer-first")
    p.add_argument("--discount-rate", type=float, default=.75)
    p.add_argument("--block-cost", type=float, default=10.0)
    p.add_argument("--holding-vm", type=float, default=1.0)
    p.add_argument("--holding-cont", type=float, default=1.0)
    p.add_argument("--lambda-min", type=int, default=1)
    p.add_argument("--lambda-max", type=int, default=10)
    p.add_argument("--lambdas", type=float, nargs="+", help="Explicit arrival rates.")
    p.add_argument("--output", type=Path, default=Path("aggregated_results"))
    p.add_argument("--save-states", action="store_true", help="Export per-state diagnostic CSV.")
    p.add_argument("--max-states", type=int, default=50000)
    args = p.parse_args()
    if args.vms < 1 or args.max_states < 1:
        p.error("Require at least one VM and a positive state limit.")
    try:
        cfg = Config(
            containers=expand(args.containers, args.vms, "containers"),
            buffers=expand(args.buffer_capacity, args.vms, "buffer-capacity"),
            promotion=expand(args.promotion_rate, args.vms, "promotion-rate"),
            service=expand(args.service_rate, args.vms, "service-rate"),
            admission=args.admission, alpha=args.discount_rate, block_cost=args.block_cost,
            holding_vm=args.holding_vm, holding_cont=args.holding_cont,
        )
        loads = args.lambdas if args.lambdas is not None else list(range(args.lambda_min,args.lambda_max+1))
        if not loads or len(set(loads)) != len(loads) or any(not np.isfinite(x) or x <= 0 for x in loads):
            raise ValueError("Specify distinct positive arrival rates.")
        mdp = AggregatedMDP(cfg,args.max_states)
    except ValueError as exc:
        p.error(str(exc))

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"N={cfg.N}, K={cfg.containers}, B={cfg.buffers}, "
          f"{cfg.admission}: {mdp.M:,} aggregate states", flush=True)
    results = []
    state_file = args.output / "aggregated_state_diagnostics.csv"
    for j, lam in enumerate(loads):
        if args.save_states:
            record, states = mdp.solve(lam, include_states=True)
            states.to_csv(state_file, index=False, mode="w" if j == 0 else "a", header=j==0)
        else:
            record = mdp.solve(lam)
        results.append(record)
        print(f"lambda={lam:g}: D_JSQ={100*record['strict_disagreement_probability']:.3f}%, "
              f"JSQ gap={record['discounted_jsq_gap_pct_from_empty']:.3f}%, "
              f"DS-JSQ gap={record['discounted_direct_start_jsq_gap_pct_from_empty']:.3f}%, "
              f"PI iterations={record['pi_iterations']}", flush=True)
    out = args.output / "aggregated_benchmark_results.csv"
    pd.DataFrame(results).to_csv(out,index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
