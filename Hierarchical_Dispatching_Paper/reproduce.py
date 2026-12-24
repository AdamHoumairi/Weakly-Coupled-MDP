"""Single entry point for numerical reproduction of the revised manuscript.

USAGE: python reproduce.py [--simulate] [--output DIRECTORY]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

import MDP_stationary_benchmark as micro
from MDP_aggregated_benchmark import Config, AggregatedMDP, ADMISSION_RULES
from diagnostics import (
    write_diagnostics, cross_check, check_lumping, check_reference,
)

ROOT = Path(__file__).resolve().parent

# Experimental configuration grids and saved-data verification.
def references() -> pd.DataFrame:
    """60 primary configurations, 12 sensitivity configurations, 2 validation pilots."""
    out = []
    def add(experiment, cfg, lambdas):
        model=AggregatedMDP(cfg)
        for lam in lambdas:
            out.append({"experiment":experiment, **model.solve(lam)})
    for k in (2,4):
        for admission in ADMISSION_RULES:
            add("main_sweep", Config(containers=(k,k), admission=admission), range(1,11))
    base=Config()
    for a in (0.25,1.50):
        add("discount_sensitivity",replace(base, alpha=a),(4,8))
    for p in (0.5,2.0):
        add("promotion_sensitivity",replace(base,promotion=(p,p)),(4,8))
    for c in (5.,20.):
        add("blocking_cost_sensitivity",replace(base,block_cost=c),(4,8))
    add("larger_pool",Config(containers=(5,5)),(4,8))
    return pd.DataFrame(out)


def extensions() -> pd.DataFrame:
    out=[]
    for label,cfg,loads in (
        ("larger_pool", Config(containers=(8,8)),(8,16)),
        ("three_vms", Config(containers=(4,4,4),buffers=(1,1,1),
                             promotion=(1.,1.,1.),service=(1.,1.,1.)),(6,12)),
        ("heterogeneous_service",Config(service=(1.,1.5)),(5,10)),
        ("larger_feeder",Config(buffers=(2,2)),(4,8)),
    ):
        for admission in ADMISSION_RULES:
            m=AggregatedMDP(replace(cfg,admission=admission))
            for lam in loads:
                out.append({"experiment":label, **m.solve(lam)})
    return pd.DataFrame(out)


def compare_saved(actual, reference_path, keys, drop=()):
    """Compare numerical results to the supplied reference data (not bitwise equality)."""
    expected=pd.read_csv(reference_path)
    # Pandas loads mixed scalar/tuple columns as strings. Normalize key representations.
    def index(df):
        df=df.copy()
        for col in keys:
            if col in ("service_rate","promotion_rate"):
                df[col]=df[col].map(lambda x: ",".join(f"{float(i):g}" for i in str(x).split(",")))
        if df.duplicated(keys).any():
            raise ValueError(f"Duplicate configuration keys for {reference_path.name}")
        return df.set_index(keys).sort_index()
    ref=index(expected)
    act=index(actual)
    assert len(ref)==len(act) and ref.index.equals(act.index), reference_path.name
    errors=[]
    for key in ref.columns:
        if key in drop:
            continue
        assert key in act, key
        if pd.api.types.is_numeric_dtype(ref[key]):
            np.testing.assert_allclose(act[key].to_numpy(dtype=float),ref[key].to_numpy(dtype=float),
                                       atol=1e-8,rtol=1e-9,equal_nan=True,
                                       err_msg=f"{reference_path.name}: {key}")
            err=np.abs(act[key].to_numpy(dtype=float)-ref[key].to_numpy(dtype=float))
            errors.append(float(np.nanmax(err)) if len(err) else 0.)
        else:
            assert act[key].astype(str).equals(ref[key].astype(str)), key
    print(f"{reference_path.name}: {len(ref)} configurations matched; "
          f"max absolute numeric difference {max(errors):.3g}")


# Export numerical Tables 3--7.
def write_tables(ref: pd.DataFrame, ext: pd.DataFrame, counts: pd.DataFrame, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    main=ref.loc[ref.experiment.eq("main_sweep")]
    p=main.loc[main.K.eq(4)&main["lambda"].eq(4)]
    table3=p[["admission","strict_disagreement_probability",
              "mean_discounted_one_decision_loss_per_arrival",
              "discounted_jsq_gap_pct_from_empty"]].copy()
    table3["strict_disagreement_pct"]=100*table3.pop("strict_disagreement_probability")
    table3.to_csv(output/"table3_admission_rules.csv",index=False)

    table4=counts.loc[counts.weighting.eq("labeled"),
                      ["admission","K","monotonicity_violations","monotonicity_comparisons",
                       "schur_violations","schur_comparisons"]].copy()
    table4.to_csv(output/"table4_projected_value.csv",index=False)
    rows=[]
    for k in (2,4):
        for lam in (4,8):
            row=main.loc[main.admission.eq("buffer-first")&main.K.eq(k)&main["lambda"].eq(lam)].iloc[0]
            for policy in ("jsq","direct_start_jsq","random_feasible","mdp"):
                rows.append(dict(K=k,lambda_=lam,policy=policy,
                                 blocking_pct=100*row[f"blocking_prob_{policy}"],
                                 mean_jobs=row[f"avg_queue_length_{policy}"],
                                 average_cost_rate=row[f"average_cost_rate_{policy}"],
                                 discounted_cost_empty=row[f"discounted_cost_empty_{policy}"]))
    pd.DataFrame(rows).rename(columns={"lambda_":"lambda"}).to_csv(
        output/"table5_stationary_performance.csv",index=False)
    s=ref.loc[ref.experiment.isin(["main_sweep","discount_sensitivity",
                                "blocking_cost_sensitivity","promotion_sensitivity"])
              &ref.admission.eq("buffer-first")&ref.K.eq(4)&ref["lambda"].isin([4,8])].copy()
    s["strict_disagreement_pct"]=100*s.strict_disagreement_probability
    s[["experiment","lambda","discount_rate","block_cost","promotion_rate",
       "strict_disagreement_pct","discounted_jsq_gap_pct_from_empty",
       "discounted_direct_start_jsq_gap_pct_from_empty"]].to_csv(
        output/"table6_sensitivity.csv",index=False)
    ext[["experiment","N","K","buffer_capacity","service_rate","lambda","admission",
         "discounted_jsq_gap_pct_from_empty","discounted_direct_start_jsq_gap_pct_from_empty"]].to_csv(
        output/"table7_extended_configurations.csv",index=False)
    print("Tidy CSV versions of numerical Tables 3--7 exported.")


# Figure 2: stationary-weighted disagreement.
STYLES = {
    "buffer-first": ("Buffer-first", "#005A91", "-", "o"),
    "container-first": ("Container-first", "#B44A00", "--", "^"),
    "work-conserving": ("Work-conserving", "#00694F", ":", "s"),
}


def plot_stationary_disagreement(csv_path, output_path):
    data = pd.read_csv(csv_path)
    data = data.loc[
        data["experiment"].eq("main_sweep")
        & data["K"].isin([2, 4])
        & data["admission"].isin(STYLES)
    ]
    index = pd.MultiIndex.from_product(
        [[2, 4], list(STYLES), range(1, 11)], names=["K", "admission", "lambda"]
    )
    probability = data.set_index(list(index.names))["strict_disagreement_probability"]
    if not probability.index.is_unique or set(probability.index) != set(index):
        raise ValueError("Expected one main-sweep result for each K, admission rule, and arrival rate.")
    if not probability.between(0, 1).all():
        raise ValueError("Disagreement probabilities must be between 0 and 1.")
    percentages = probability.reindex(index) * 100

    with plt.rc_context({"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(5.65, 2.65), sharey=True)
        fig.subplots_adjust(left=0.16, right=0.99, bottom=0.18, top=0.75, wspace=0.17)

        for panel, (ax, K) in enumerate(zip(axes, [2, 4])):
            for rule, (label, color, line, marker) in STYLES.items():
                curve = percentages.loc[(K, rule)]
                ax.plot(
                    curve.index, curve, label=label, color=color, linestyle=line,
                    marker=marker, markersize=3, linewidth=1.3,
                )
            ax.set_title(rf"({'ab'[panel]}) $K={K}$", fontsize=9.5, pad=5)
            ax.set_xlabel(r"Arrival rate $\lambda$")
            ax.set_xlim(0.7, 10.3)
            ax.set_xticks(range(1, 11))
            ax.set_ylim(-1.7, 35)
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DADDE1", linewidth=0.55)
            ax.tick_params(length=2.4)

        axes[0].set_ylabel("Strict JSQ disagreement (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=3, frameon=False,
            columnspacing=1.15, handletextpad=0.45, bbox_to_anchor=(0.56, 0.99),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", pad_inches=0.045)
        plt.close(fig)


# Figures 3 and 4: arrival-advantage landscapes.
LAMBDA = 8.0
ALPHA = 0.75
MU_VM = MU_CONT = 1.0
C_BLOCK = 10.0
ADMISSION = "buffer-first"
ADV = "arrival_adv_1_vs_2"
TOL = 1e-7
# A shared, symmetric log scale keeps small nonblocking action differences
# visible even when avoidable blocking produces larger differences.
NORM = SymLogNorm(linthresh=0.05, linscale=0.5, vmin=-8, vmax=8, base=10)
CMAP = plt.get_cmap("RdBu_r").copy()
CMAP.set_bad("#eeeeee")
TICKS = [-8, -1, -0.1, 0, 0.1, 1, 8]

def solve(b, k):
    if b.holding_vm != 1 or b.holding_cont != 1:
        raise ValueError("Expected unit holding weights for both layers.")
    states, index = b.generate_states(2, k, 1, 1, ADMISSION)
    matrices, rates, blocked, nu = b.build_transitions(
        states, index, LAMBDA, k, MU_VM, MU_CONT, ADMISSION, C_BLOCK
    )
    jsq = np.array([1 if sum(s[:k+1]) <= sum(s[k+1:]) else 2 for s in states])
    policy, value, q = b.policy_iteration(matrices, rates, nu, ALPHA, jsq)
    rho = b.stationary_distribution(b.policy_kernel(matrices, b.deterministic_policy(jsq)))
    df = b.build_advantage_dataframe(
        states, policy, q, jsq, rho, blocked, k, nu, ALPHA, LAMBDA
    )
    # Independent cross-check: compute L_a(s)=c_B b_a(s)+V*(A_a(s))
    # straight from the physical arrival transition.
    successors = np.array([[index[b.arrival_state(s, a, k, ADMISSION)]
                            for s in states] for a in (1, 2)])
    arrival_cost = C_BLOCK * blocked + value[successors]
    actual_advantage = arrival_cost[0] - arrival_cost[1]
    assert np.allclose(df[ADV], actual_advantage, atol=1e-9, rtol=0)
    assert np.max(np.abs(value - q.min(axis=0))) <= 1e-9
    assert np.max(np.abs(actual_advantage)) <= NORM.vmax
    df["delta"] = df["total1"] - df["total2"]
    df.loc[df[ADV].abs() < TOL, ADV] = 0.0
    assert np.isclose(rho.sum(), 1.0)
    print(f"K={k}: {len(states)} states, "
          f"JSQ disagreement={rho @ ~df.jsq_agree:.8%}, "
          f"mean arrival loss={rho @ df.jsq_arrival_regret:.8f}")
    return df


def colorbar(fig, image, ax, label="Arrival advantage"):
    cb = fig.colorbar(image, cax=ax, ticks=TICKS)
    cb.ax.set_yticklabels([f"{t:g}" for t in TICKS])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.5)
    cb.ax.minorticks_off()
    cb.set_label(label, fontsize=9, labelpad=5)


def configure_axes(ax, x, y):
    ax.set_xticks(x)
    ax.set_yticks(y)
    ax.tick_params(axis="both", length=2.2, pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def figure3(data, out):
    fig = plt.figure(figsize=(6.25, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[7, 11, 0.45],
                          left=0.10, right=0.89, bottom=0.20, top=0.89, wspace=0.33)
    for j, k in enumerate((2, 4)):
        ax = fig.add_subplot(gs[0,j])
        u = np.arange(2*(k+1)+1)
        v = np.arange(-(k+1), k+2)
        avg = data[k].groupby(["delta", "S_tot"])[ADV].mean()
        assert all(abs(avg.get((-d,s), np.nan) + a) < 1e-8
                   for (d,s), a in avg.items())
        grid = avg.unstack().reindex(index=v, columns=u).to_numpy()
        img = ax.imshow(grid, origin="lower", cmap=CMAP, norm=NORM,
                        extent=(u[0]-.5,u[-1]+.5,v[0]-.5,v[-1]+.5),
                        aspect="equal", interpolation="nearest")
        # Outline departures from JSQ in the *mean* advantage at unequal loads.
        departures = []
        for (d,s), a in avg.items():
            if d != 0 and a*d < 0 and abs(a) > TOL:
                ax.add_patch(Rectangle((s-.42,d-.42), .84,.84, fill=False,
                                       edgecolor="#202020", linewidth=1.1))
                departures.append((int(s),int(d),float(a)))
        configure_axes(ax, u, v)
        ax.set_anchor("S")
        ax.set_title(rf"({'ab'[j]}) $K={k}$", fontsize=10)
        ax.set_xlabel(r"Total backlog $S_{\mathrm{tot}}$")
        if j == 0:
            ax.set_ylabel(r"Occupancy difference $\Delta$")
        print(f"K={k}: macro-average reversals {departures}")
    colorbar(fig, img, fig.add_subplot(gs[0,2]), label="Mean arrival advantage")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def figure4(df, out):
    # Compare VM2 compositions with identical total occupancy of two jobs.
    # Hold both q2 and n2 fixed within each panel, unlike a marginal average.
    fig = plt.figure(figsize=(6.25, 2.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[5,5,0.28],
                          left=0.10, right=0.89, top=0.83, bottom=0.26, wspace=0.30)
    for j, (q2,n2) in enumerate(((0,2),(1,1))):
        ax = fig.add_subplot(gs[0,j])
        selected = df.loc[(df.q2_vm == q2) & (df.busy2 == n2)]
        grouped = selected.groupby(["q1_vm","busy1"])[ADV]
        assert (grouped.max()-grouped.min()).abs().max() < 1e-8
        grid = grouped.mean().unstack().reindex(index=[0,1], columns=range(5)).to_numpy()
        assert grid.shape == (2,5) and np.isfinite(grid).all()
        img = ax.imshow(grid, origin="lower", cmap=CMAP, norm=NORM,
                        extent=(-.5,4.5,-.5,1.5), aspect="equal", interpolation="nearest")
        configure_axes(ax, list(range(5)), [0,1])
        ax.set_xlabel(r"Busy containers $n_1$")
        if j==0:
            ax.set_ylabel(r"Feeder occupancy $q_1$")
        ax.set_title(rf"({'ab'[j]}) $(q_2,n_2)=({q2},{n2})$", fontsize=9.5, pad=6)
        for i in range(2):
            for n in range(5):
                val = grid[i,n]
                r,g,b,_ = CMAP(NORM(val))
                luminance = .2126*r+.7152*g+.0722*b
                label = "0" if abs(val) < TOL else f"{val:.3f}"
                ax.text(n,i,label,ha="center",va="center",
                        fontsize=7.5, color="white" if luminance < .46 else "#171717")
        print(f"VM2 composition {(q2,n2)}; rows q1=0,1:\n{grid}")
    colorbar(fig, img, fig.add_subplot(gs[0,2]))
    fig.savefig(out, bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def plot_arrival_advantage(output):
    """Build the advantage figures independently from the labeled-state solver."""
    output.mkdir(parents=True, exist_ok=True)
    data = {k: solve(micro, k) for k in (2, 4)}
    with plt.rc_context({"font.size": 8.5, "pdf.fonttype": 42,
                         "axes.unicode_minus": True}):
        figure3(data, output / "figure3_arrival_advantage.pdf")
        figure4(data[4], output / "figure4_composition_advantage.pdf")


# Figures 5 and 6: exact stationary performance.
JSQ = "#005A91"
DIRECT_START = "#B44A00"
MDP = "#00694F"
ARRIVAL_RATES = range(1, 11)
POLICIES = ("jsq", "direct_start_jsq", "mdp")


def plot_performance(data, metric, scale, absolute_label, difference_label,
                     upper_limits, tick_steps, output):
    with plt.rc_context({
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }):
        fig, axes = plt.subplots(
            2, 2, figsize=(5.65, 3.65), sharex=True, sharey="row",
            gridspec_kw={"height_ratios": [1.9, 1]},
        )
        fig.subplots_adjust(
            left=0.16, right=0.99, bottom=0.14, top=0.81, wspace=0.16, hspace=0.18,
        )

        for panel, K in enumerate((2, 4)):
            results = data.loc[K]
            top, bottom = axes[:, panel]
            series = {
                policy: scale * results[f"{metric}_{policy}"]
                for policy in POLICIES
            }
            top.plot(
                results.index, series["jsq"], label="JSQ", color=JSQ, linestyle="--",
                marker="x", markersize=3.7, linewidth=1.15, zorder=4,
            )
            top.plot(
                results.index, series["direct_start_jsq"], label="Direct-start JSQ",
                color=DIRECT_START, linestyle="none", marker="o", fillstyle="none",
                markersize=5.0, markeredgewidth=1.05, zorder=3,
            )
            top.plot(
                results.index, series["mdp"], label="Discounted MDP", color=MDP,
                marker=".", markersize=2.0, linewidth=1.2, zorder=2,
            )
            top.set_title(rf"({'ab'[panel]}) $K={K}$", fontsize=9.5, pad=6)
            bottom.plot(
                results.index, series["jsq"] - series["mdp"], color=JSQ,
                marker="x", markersize=3.5, linewidth=1.2,
            )
            bottom.axhline(0, color="#747B83", linewidth=0.65, zorder=1)
            bottom.set_xlabel(r"Arrival rate $\lambda$")
            bottom.set_xlim(0.7, 10.3)
            bottom.set_xticks(ARRIVAL_RATES)

            for ax, limit, step in zip((top, bottom), upper_limits, tick_steps):
                ax.set_ylim(-0.035 * limit, limit)
                ax.yaxis.set_major_locator(MultipleLocator(step))
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#DADDE1", linewidth=0.55)
                ax.tick_params(length=2.4)

        axes[0, 0].set_ylabel(absolute_label)
        axes[1, 0].set_ylabel(difference_label)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=3, frameon=False,
            columnspacing=1.15, handletextpad=0.45, bbox_to_anchor=(0.55, 0.99),
        )
        fig.savefig(output, bbox_inches="tight", pad_inches=0.045)
        plt.close(fig)


def plot_stationary_performance(csv_path, output_dir):
    data = pd.read_csv(csv_path)
    sweep = data.loc[
        data["experiment"].eq("main_sweep") & data["admission"].eq("buffer-first")
    ].set_index(["K", "lambda"])
    expected = pd.MultiIndex.from_product([[2, 4], ARRIVAL_RATES], names=["K", "lambda"])
    if not sweep.index.is_unique or set(sweep.index) != set(expected):
        raise ValueError("Expected one buffer-first main-sweep result for each K and arrival rate.")
    sweep = sweep.reindex(expected)
    columns = [
        f"{metric}_{policy}"
        for metric in ("blocking_prob", "avg_queue_length") for policy in POLICIES
    ]
    if not np.isfinite(sweep[columns]).all().all():
        raise ValueError("Expected finite blocking and occupancy values for all three policies.")

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_performance(
        sweep, "blocking_prob", 100, "Blocking probability (%)",
        "JSQ minus MDP\n(percentage points)", (68, 0.91), (20, 0.4),
        output_dir / "figure5_stationary_blocking.pdf",
    )
    plot_performance(
        sweep, "avg_queue_length", 1, "Mean occupancy (jobs)",
        "JSQ minus MDP\n(jobs)", (9.3, 0.44), (2, 0.2),
        output_dir / "figure6_stationary_occupancy.pdf",
    )


# End-to-end reproduction.
def run(output: Path, validate: bool, simulate: bool, seed: int):
    output=output.resolve()
    data=output/"data"; figures=output/"figures"
    data.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    ref=references()
    ext=extensions()
    ref.to_csv(data/"stationary_benchmark_reproduced.csv",index=False)
    ext.to_csv(data/"aggregated_extension_reproduced.csv",index=False)
    keys=["experiment","K","lambda","admission","promotion_rate","service_rate",
          "block_cost","discount_rate"]
    compare_saved(ref,ROOT/"data/stationary_benchmark_final.csv",keys)
    compare_saved(ext, ROOT/"data/aggregated_extension_pilot.csv",
                  keys+["N","buffer_capacity"], drop=("pi_iterations",))
    write_diagnostics(data)
    write_tables(ref, ext, pd.read_csv(data/"projection_diagnostic_counts.csv"),
                 output/"tables")
    if validate:
        check_lumping(micro)
        check_reference(ROOT/"data/stationary_benchmark_final.csv")
    plot_stationary_disagreement(data/"stationary_benchmark_reproduced.csv",
                                 figures/"figure2_stationary_disagreement.pdf")
    plot_arrival_advantage(figures)
    plot_stationary_performance(data/"stationary_benchmark_reproduced.csv", figures)
    if simulate:
        cross_check(data/"simulation_cross_check.csv", seed)
    print(f"Reproduction completed: {output}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"reproduced")
    p.add_argument("--skip-lumped-validation",action="store_true",
                   help="Skip microscopic transition and value validation (faster).")
    p.add_argument("--simulate",action="store_true",
                   help="Also run the six event-driven trajectories.")
    p.add_argument("--seed",type=int,default=0)
    args=p.parse_args()
    run(args.output, not args.skip_lumped_validation, args.simulate,args.seed)
