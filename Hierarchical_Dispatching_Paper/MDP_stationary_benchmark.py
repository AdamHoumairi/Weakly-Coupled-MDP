"""Exact discounted benchmark for the paper's two-VM dispatching model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, eye
from scipy.sparse.linalg import spsolve


# Default configuration from the paper. Discount is now per unit of model time.
N, K, C_vm, C_cont = 2, 4, 1, 1
mu_vm = mu_cont = 1.0
holding_vm = holding_cont = 1.0
block_cost = 10.0
discount_rate = 0.75
simulation_time, burn_in = 60000, 5000
lambda_min, lambda_max = 1, 10
ADMISSION_RULES = ("buffer-first", "container-first", "work-conserving")


def generate_states(N, K, C_vm, C_cont, admission="buffer-first"):
    """Keep the manuscript's labeled binary occupancy states."""
    if N != 2 or C_vm != 1 or C_cont != 1 or K < 1:
        raise ValueError("This benchmark requires two VMs and unit capacities.")
    if admission not in ADMISSION_RULES:
        raise ValueError(f"Unknown admission rule: {admission}")

    width = K + 1
    states = []
    for index in range(2 ** (N * width)):
        state = tuple((index >> bit) & 1 for bit in range(N * width))
        if admission == "work-conserving" and any(
            state[base] and not all(state[base + 1:base + width])
            for base in range(0, len(state), width)
        ):
            continue
        states.append(state)
    return states, {state: i for i, state in enumerate(states)}


def idle_container(state, base, K):
    return next(
        (pos for pos in range(base + 1, base + K + 1) if not state[pos]),
        None,
    )


def arrival_state(state, action, K, admission):
    """Return the post-arrival state. An unchanged state means one lost arrival."""
    base = (action - 1) * (K + 1)
    idle = idle_container(state, base, K)
    if admission == "buffer-first" and not state[base]:
        destination = base
    elif idle is not None:
        destination = idle
    elif not state[base]:
        destination = base
    else:
        return state

    next_state = list(state)
    next_state[destination] = 1
    return tuple(next_state)


def internal_events(state, K, mu_vm, mu_cont, admission):
    """List (rate, next state) for actual promotions and service completions."""
    events = []
    for base in range(0, len(state), K + 1):
        idle = idle_container(state, base, K)
        if admission != "work-conserving" and state[base] and idle is not None:
            promoted = list(state)
            promoted[base] = 0
            promoted[idle] = 1
            events.append((mu_vm, tuple(promoted)))

        for pos in range(base + 1, base + K + 1):
            if state[pos]:
                completed = list(state)
                if admission == "work-conserving" and state[base]:
                    completed[base] = 0  # The waiting job fills the vacancy immediately.
                else:
                    completed[pos] = 0
                events.append((mu_cont, tuple(completed)))
    return events


def build_transitions(states, state_to_index, lambda_rate, K, mu_vm, mu_cont,
                      admission, block_cost):
    """Uniformize at a constant rate and construct expected cost rates."""
    rate = lambda_rate + N * (mu_vm + K * mu_cont)
    n_states = len(states)
    blocked = np.zeros((N, n_states), dtype=bool)
    costs = np.empty((N, n_states))
    transitions = [([], [], []) for _ in range(N)]

    for i, state in enumerate(states):
        internal = internal_events(state, K, mu_vm, mu_cont, admission)
        dummy_rate = rate - lambda_rate - sum(r for r, _ in internal)
        buffered = sum(state[::K + 1])
        holding = holding_vm * buffered + holding_cont * (sum(state) - buffered)
        for action, (rows, columns, values) in enumerate(transitions, start=1):
            after_arrival = arrival_state(state, action, K, admission)
            blocked[action - 1, i] = after_arrival == state
            costs[action - 1, i] = holding + lambda_rate * block_cost * blocked[action - 1, i]
            events = internal + [(lambda_rate, after_arrival), (max(0.0, dummy_rate), state)]
            for event_rate, after in events:
                rows.append(i)
                columns.append(state_to_index[after])
                values.append(event_rate / rate)

    matrices = [
        coo_matrix((values, (rows, columns)), shape=(n_states, n_states)).tocsr()
        for rows, columns, values in transitions
    ]
    return matrices, costs, blocked, rate


def policy_kernel(matrices, probabilities):
    return sum(
        matrix.multiply(weights[:, None])
        for matrix, weights in zip(matrices, probabilities)
    ).tocsr()


def deterministic_policy(actions):
    """Represent the two one-based actions as per-state action probabilities."""
    return np.array([actions == 1, actions == 2], dtype=float)


def discounted_policy_value(kernel, step_costs, beta):
    """Evaluate a fixed policy on every state for the discounted objective."""
    identity = eye(kernel.shape[0], format="csr")
    return spsolve(identity - beta * kernel, step_costs)


def policy_iteration(matrices, costs, rate, discount_rate, initial_policy,
                     tol=1e-9, max_iter=1000):
    """Solve the discounted continuous-time objective by policy iteration."""
    beta = rate / (rate + discount_rate)
    step_costs = costs / (rate + discount_rate)
    policy = initial_policy.copy()
    state_indices = np.arange(len(policy))

    for _ in range(max_iter):
        kernel = policy_kernel(matrices, deterministic_policy(policy))
        value = discounted_policy_value(kernel, step_costs[policy - 1, state_indices], beta)
        action_values = step_costs + beta * np.array([matrix @ value for matrix in matrices])
        best = action_values.min(axis=0)
        if np.max(np.abs(value - best)) <= tol:
            return policy, value, action_values
        # Keep the current optimal action on ties to avoid switching on roundoff.
        improve = action_values[policy - 1, state_indices] > best + tol / 2
        policy[improve] = action_values[:, improve].argmin(axis=0) + 1

    raise RuntimeError("Policy iteration did not meet the Bellman residual tolerance.")


def stationary_distribution(kernel):
    """Solve the time-stationary law using the fixed-rate uniformized kernel."""
    n = kernel.shape[0]
    equations = (eye(n, format="csc") - kernel.T).tolil()
    # Fix the mass of the empty state, then normalize. All policies can reach
    # the empty state under the positive service and promotion rates.
    equations[0, :] = csr_matrix(([1.0], ([0], [0])), shape=(1, n))
    rhs = np.zeros(n)
    rhs[0] = 1.0
    stationary = spsolve(equations.tocsc(), rhs)
    stationary /= stationary.sum()
    if (not np.isfinite(stationary).all() or stationary.min() < -1e-10
            or np.max(np.abs(kernel.T @ stationary - stationary)) > 1e-9):
        raise RuntimeError("Invalid stationary distribution.")
    stationary = np.maximum(stationary, 0.0)
    return stationary / stationary.sum()


def build_advantage_dataframe(states, policy, Q, jsq, stationary, blocked,
                              K, rate, discount_rate, lambda_rate):
    occupancies = np.asarray(states)
    queue1, queue2 = occupancies.T[[0, K + 1]]
    active1 = occupancies[:, 1:K + 1].sum(axis=1)
    active2 = occupancies[:, K + 2:].sum(axis=1)
    data = {
        "state": states,
        "q1_vm": queue1,
        "q2_vm": queue2,
        "busy1": active1,
        "busy2": active2,
        "total1": queue1 + active1,
        "total2": queue2 + active2,
        "S_tot": queue1 + queue2 + active1 + active2,
        "opt_action": policy,
        "jsq_action": jsq,
        "Q1": Q[0],
        "Q2": Q[1],
        "adv_1_vs_2": Q[0] - Q[1],
        "arrival_adv_1_vs_2": (Q[0] - Q[1]) * (rate + discount_rate) / lambda_rate,
        "jsq_stationary_mass": stationary,
        "forced_blocking": blocked.all(axis=0),
    }
    for vm in range(2):
        for container in range(K):
            data[f"q{vm + 1}_c{container + 1}"] = occupancies[:, vm * (K + 1) + container + 1]
    df = pd.DataFrame(data)
    # Only the arriving job's transition and loss depend on the action.
    # Undo its uniformized weight to express the residual per arrival.
    step_gap = Q[jsq - 1, np.arange(len(jsq))] - Q.min(axis=0)
    arrival_gap = np.maximum(step_gap, 0.0) * (rate + discount_rate) / lambda_rate
    df["jsq_agree"] = arrival_gap <= 1e-7
    df["jsq_arrival_regret"] = np.where(df["jsq_agree"], 0.0, arrival_gap)
    return df


def evaluate_policy(matrices, costs, blocked, occupancies, probabilities):
    stationary = stationary_distribution(policy_kernel(matrices, probabilities))
    loss = (probabilities * blocked).sum(axis=0)
    forced = blocked.all(axis=0)
    return stationary, {
        "blocking_prob": stationary @ loss,
        "avg_queue_length": stationary @ occupancies,
        "average_cost_rate": stationary @ (probabilities * costs).sum(axis=0),
        "avoidable_blocking_prob": stationary @ (loss * ~forced),
    }


def simulate_performance(lambda_rate, policy, K, mu_vm, mu_cont, admission, seed,
                         simulation_time=simulation_time, burn_in=burn_in):
    """Validate steady-state estimates with the same physical event rules."""
    rng = np.random.default_rng(seed)
    state = (0,) * (N * (K + 1))
    time, occupancy_integral = 0.0, 0.0
    blocked_jobs, arrivals = 0, 0

    while time < simulation_time:
        internal = internal_events(state, K, mu_vm, mu_cont, admission)
        total_rate = lambda_rate + sum(rate for rate, _ in internal)
        next_time = time + rng.exponential(1.0 / total_rate)
        interval = max(0.0, min(next_time, simulation_time) - max(time, burn_in))
        occupancy_integral += sum(state) * interval
        if next_time >= simulation_time:
            break

        time = next_time
        draw = rng.random() * total_rate
        if draw < lambda_rate:
            after_arrival = arrival_state(state, policy[state], K, admission)
            if time >= burn_in:
                arrivals += 1
                blocked_jobs += after_arrival == state
            state = after_arrival
        else:
            draw -= lambda_rate
            for rate, next_state in internal:
                if draw < rate:
                    state = next_state
                    break
                draw -= rate

    return (
        blocked_jobs / arrivals if arrivals else np.nan,
        occupancy_integral / (simulation_time - burn_in),
    )


def run_for_lambda_sweep(args):
    states, state_to_index = generate_states(N, args.containers, C_vm, C_cont, args.admission)
    K = args.containers
    occupancies = np.asarray([sum(state) for state in states])
    busy_containers = occupancies - np.asarray([sum(state[::K + 1]) for state in states])
    jsq = np.array([1 if sum(state[:K + 1]) <= sum(state[K + 1:]) else 2 for state in states])
    jsq_probabilities = deterministic_policy(jsq)
    direct_jsq = jsq.copy()
    for i, state in enumerate(states):
        after = [arrival_state(state, action, K, args.admission) for action in (1, 2)]
        direct_start = [
            sum(next_state[::K + 1]) == sum(state[::K + 1]) and next_state != state
            for next_state in after
        ]
        if direct_start[0] != direct_start[1]:
            direct_jsq[i] = 1 if direct_start[0] else 2

    all_advantage, all_stationary, all_agreement, simulation = [], [], [], []
    for lambda_rate in range(args.lambda_min, args.lambda_max + 1):
        matrices, costs, blocked, rate = build_transitions(
            states, state_to_index, lambda_rate, K, args.promotion_rate,
            args.service_rate, args.admission, args.block_cost,
        )
        optimal, value, Q = policy_iteration(
            matrices, costs, rate, args.discount_rate, jsq,
        )
        admissible = ~blocked | blocked.all(axis=0)
        random_feasible = admissible / admissible.sum(axis=0)
        policies = {
            "jsq": jsq_probabilities,
            "mdp": deterministic_policy(optimal),
            "direct_start_jsq": deterministic_policy(direct_jsq),
            "random_feasible": random_feasible,
        }
        configuration = {
            "lambda": lambda_rate,
            "K": K,
            "admission": args.admission,
            "promotion_rate": args.promotion_rate,
            "service_rate": args.service_rate,
            "block_cost": args.block_cost,
            "discount_rate": args.discount_rate,
        }
        exact = configuration.copy()
        beta = rate / (rate + args.discount_rate)
        for name, probabilities in policies.items():
            stationary, metrics = evaluate_policy(
                matrices, costs, blocked, occupancies, probabilities,
            )
            arrival_throughput = lambda_rate * (1.0 - metrics["blocking_prob"])
            completion_throughput = args.service_rate * (stationary @ busy_containers)
            if not np.isclose(arrival_throughput, completion_throughput, atol=1e-9, rtol=1e-9):
                raise RuntimeError(f"Stationary flow balance failed for {name}.")

            policy_value = value if name == "mdp" else discounted_policy_value(
                policy_kernel(matrices, probabilities),
                (probabilities * costs).sum(axis=0) / (rate + args.discount_rate),
                beta,
            )
            metrics["discounted_cost_empty"] = policy_value[0]
            metrics["max_abs_discounted_value_difference"] = np.max(np.abs(policy_value - value))
            exact.update({f"{metric}_{name}": number for metric, number in metrics.items()})
            if name == "jsq":
                stationary_jsq = stationary

        all_stationary.append(exact)

        df = build_advantage_dataframe(
            states, optimal, Q, jsq, stationary_jsq, blocked,
            K, rate, args.discount_rate, lambda_rate,
        )
        all_advantage.append(df.assign(**configuration))
        all_agreement.append({
            **configuration,
            "A_lambda": df["jsq_agree"].mean(),
            "stationary_agreement": stationary_jsq @ df["jsq_agree"],
            "strict_disagreement_probability": stationary_jsq @ ~df["jsq_agree"],
            "forced_blocking_probability": stationary_jsq @ df["forced_blocking"],
            "mean_discounted_one_decision_loss_per_arrival": stationary_jsq @ df["jsq_arrival_regret"],
        })

        if args.simulate:
            row = {**configuration, "seed": args.seed}
            for name, actions in (("jsq", jsq), ("mdp", optimal)):
                block, occupancy = simulate_performance(
                    lambda_rate, dict(zip(states, actions)), K, args.promotion_rate,
                    args.service_rate, args.admission, args.seed,
                )
                row[f"blocking_prob_{name}"] = block
                row[f"avg_queue_length_{name}"] = occupancy
            simulation.append(row)

        print(f"K={K}, lambda={lambda_rate}, {args.admission} done", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(all_advantage, ignore_index=True).to_csv(
        args.output / "advantage_jsq_data_all_lambda.csv", index=False,
    )
    pd.DataFrame(all_stationary).to_csv(args.output / "stationary_results.csv", index=False)
    pd.DataFrame(all_agreement).to_csv(args.output / "jsq_agreement_by_lambda.csv", index=False)
    if simulation:
        pd.DataFrame(simulation).to_csv(args.output / "jsq_simulation_results.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__ or "Two-VM dispatching benchmark")
    parser.add_argument("--containers", type=int, default=K)
    parser.add_argument("--lambda-min", type=int, default=lambda_min)
    parser.add_argument("--lambda-max", type=int, default=lambda_max)
    parser.add_argument("--admission", choices=ADMISSION_RULES, default=ADMISSION_RULES[0])
    parser.add_argument("--discount-rate", type=float, default=discount_rate)
    parser.add_argument("--promotion-rate", type=float, default=mu_vm)
    parser.add_argument("--service-rate", type=float, default=mu_cont)
    parser.add_argument("--block-cost", type=float, default=block_cost)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.containers < 1 or not 1 <= args.lambda_min <= args.lambda_max:
        parser.error("Use at least one container and positive ordered arrival-rate bounds.")
    rates = [args.discount_rate, args.promotion_rate, args.service_rate]
    if not all(np.isfinite(rate) and rate > 0 for rate in rates):
        parser.error("Discount, promotion and service rates must be positive and finite.")
    if not np.isfinite(args.block_cost) or args.block_cost < 0:
        parser.error("Blocking penalty must be nonnegative and finite.")
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")
    run_for_lambda_sweep(args)


if __name__ == "__main__":
    main()
