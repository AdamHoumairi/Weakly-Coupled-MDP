# Hierarchical Dispatching in VM–Container Systems
## Exact MDP Benchmarking and Structural Diagnostics of JSQ

Reproducibility materials for the manuscript by **Adam Houmairi, Yassine Maleh, and Soufyane Mounir**.

The study uses an exact discounted continuous-time Markov decision process (CTMDP) to assess routing under buffer-first, container-first, and work-conserving admission. The implementation uses fixed-rate uniformization, charges the blocking penalty only for lost arrivals, and evaluates stationary performance separately from the discounted objective. The exact aggregate representation uses feeder occupancy and busy-container counts.

## Reproduce the results

Use Python 3.12 (tested). From this folder, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

For the supplementary event-driven simulation cross-check, run:

```bash
python reproduce.py --simulate
```

Both commands generate data, numerical tables, and Figures 2–6 in `reproduced/` without modifying the supplied reference data. The simulation option adds six trajectories (JSQ and the discounted MDP for each admission rule), using seed 0, 60,000 model time units, and 5,000 burn-in units. The exact stationary evaluations are deterministic and do not require simulation. No external data or credentials are needed.

Use `--output DIRECTORY` to choose another output folder, or `--skip-lumped-validation` to skip the independent labeled-state lumpability check.

## Repository layout

This compact package contains nine files, including the hidden `.gitignore`.

| File | Description |
| --- | --- |
| `MDP_stationary_benchmark.py` | Labeled-state CTMDP solver and event-driven simulation (two VMs, unit capacities). |
| `MDP_aggregated_benchmark.py` | Exact count-state solver for multiple VMs, larger buffers, and heterogeneous rates. |
| `diagnostics.py` | Structural tests, tie-breaking, projection sensitivity, aggregation validation, and simulation cross-check. |
| `reproduce.py` | Experiment grids, reference-data comparisons, table export, and figure generation. |
| `data/stationary_benchmark_final.csv` | 74 reference benchmark configurations. |
| `data/aggregated_extension_pilot.csv` | 24 extended configurations. |
| `requirements.txt` | Tested package versions. |
| `README.md` | This guide. |
| `.gitignore` | Excludes generated outputs, environments, and caches. |

The additional diagnostic CSVs, numerical tables, and five figure PDFs are generated on demand rather than stored as duplicate repository files.

## Experimental configurations

The reference system has N = 2 VMs, feeder capacity B = 1, K ∈ {2, 4} single-capacity containers per VM, and Poisson arrivals at rates λ ∈ {1, …, 10}. The common promotion and per-container service rates are both 1. The continuous-time discount rate is α = 0.75, holding costs are 1 at both layers, and the blocking penalty is 10 per lost arrival. The Bellman residual tolerance is 1e-9 and the numerical diagnostic tolerance is 1e-7.

- **Buffer-first:** the feeder is preferred; if it is full an idle container may be used directly.
- **Container-first:** an idle container is preferred; if all containers are busy an available feeder slot may be used.
- **Work-conserving:** waiting jobs start service immediately when a container becomes idle.

Under the finite-rate promotion mechanisms, one job is promoted per enabled promotion event at the specified promotion rate. The total service completion rate of a VM with n_i busy containers is n_i times its per-container service rate. A routed arrival is lost if the selected VM is saturated. The labeled-state implementation selects the first available container by index.

The four evaluated policies are the discounted MDP, JSQ (minimum feasible feeder-plus-container occupancy), DS-JSQ (prioritizes immediate service, then JSQ), and uniform random feasible routing. Remaining deterministic routing ties favor the lowest-index VM.

The 74 reference configurations consist of 60 main-sweep configurations, 12 sensitivity configurations (varying α ∈ {0.25, 1.50}, blocking penalty ∈ {5, 20}, or promotion rate ∈ {0.5, 2} with K = 4 and λ ∈ {4, 8} under buffer-first admission), and two K = 5 validation pilots.

The extended experiments vary one parameter from (N, K, B) = (2, 4, 1):

| Extension | Changed parameter | λ |
| --- | --- | --- |
| Larger pool | K = 8 | 8, 16 |
| Three VMs | N = 3 | 6, 12 |
| Heterogeneous service | Rates (1, 1.5) | 5, 10 |
| Larger feeder | B = 2 | 4, 8 |

Every extension uses all three admission mechanisms, giving 24 configurations. The heterogeneous robustness check also swaps the service rates.

## Individual experiments

Run the labeled solver independently:

```bash
python MDP_stationary_benchmark.py --containers 4 --admission buffer-first --lambda-min 1 --lambda-max 10 --output reproduced/labeled_bf
```

Run the exact aggregate solver, with optional per-state diagnostics:

```bash
python MDP_aggregated_benchmark.py --vms 3 --containers 4 --buffer-capacity 1 --lambdas 6 12 --admission buffer-first --save-states --output reproduced/three_vms
```

To explore heterogeneous rates:

```bash
python MDP_aggregated_benchmark.py --service-rate 1 1.5 --lambdas 5 10 --admission buffer-first --output reproduced/heterogeneous
```

## Generated outputs

- `reproduced/data/`: recalculated reference and extended results; tie-breaking diagnostics, projected value tests under both weighting conventions, projected advantage bins, fixed-state promotion example, and heterogeneous tie-breaking comparison. The simulation CSV is added when using `--simulate`.
- `reproduced/tables/`: tidy CSV representations of numerical Tables 3–7 (admission rules, structural tests, reference stationary performance, sensitivity analysis, extended configurations).
- `reproduced/figures/`: Figure 2 (stationary disagreement), Figures 3–4 (arrival advantage landscapes), Figures 5–6 (stationary blocking and occupancy).

Key data conventions:

- `blocking_prob_*` and `strict_disagreement_probability` are fractions, not percentages.
- `avg_queue_length_*` is time-stationary mean **total occupancy**, including feeder and in-service jobs; the legacy name is retained for compatibility.
- `average_cost_rate_*` is stationary cost per model time unit. `discounted_cost_empty_*` is the separately optimized discounted cost from the empty state.
- `discounted_*_gap_pct_from_empty` already has the factor of 100 included.
- `max_abs_discounted_value_difference_*` checks the full state space. A zero rounded empty-state gap alone does not establish policy identity.
- `mean_discounted_one_decision_loss_per_arrival` is the tolerance-filtered stationary expectation under JSQ, not the mean conditional on disagreement.
- `A_lambda` is a legacy uniform labeled-state agreement metric; the main manuscript uses **stationary-weighted strict disagreement** and treats tied optimal decisions as agreement.
- The descriptive projections have two weighting conventions: uniform labeled microstates (multiplicity-weighted count states) and uniform distinct count states. They must not be confused with the exact Markov aggregation.

Action IDs in exported state diagnostics are one-based. Figures 3–4 are regenerated using the independent labeled-state solver.

## Verification

In the tested environment, the reproduction reproduces the 74 saved configurations across 33 metrics with maximum discrepancy below 1e-12, and the 24 extended configurations with maximum discrepancy near floating-point precision (excluding solver-dependent iteration counts). The independent lumpability test verifies the transition and value correspondence across 24 configurations. The exact structural counts and numerical tables are reproduced. The five regenerated figure PDFs match the previous supplied figures. The six simulation trajectories gave maximum absolute errors of 0.033410 percentage points in blocking and 0.016385 jobs in occupancy, consistent with the manuscript's conservative bounds.

This is a diagnostic benchmarking study. Exact count-state aggregation removes redundant container identities but does not eliminate exponential growth in the number of VMs. The optimization is discounted, not average-cost optimal control.

## Citation

Adam Houmairi, Yassine Maleh, and Soufyane Mounir. *Hierarchical Dispatching in VM–Container Systems: Exact MDP Benchmarking and Structural Diagnostics of JSQ*.

The code and data should be distributed under the applicable license of the parent repository.
