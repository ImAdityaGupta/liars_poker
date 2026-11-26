"""CPU-only precision audit of saved fixed-policy match trajectories.

No learner or VM calls. Coefficient transfers use an earlier, independent pool;
the resulting comparisons are retrospective diagnostics, not new confirmation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def arrays(pool, columns=(0, 1, 2)):
    return [(np.asarray(pool["scores"][s], dtype=float),
             np.asarray(pool["controls"][s], dtype=float)[:, columns]) for s in (0, 1)]


def coefficients(pool):
    result = []
    for y, z in arrays(pool):
        zc, yc = z-z.mean(0), y-y.mean()
        cov = zc.T @ zc / (len(y)-1)
        ridge = max(float(np.trace(cov))*1e-6, 1e-10)
        result.append(np.linalg.solve(cov+np.eye(z.shape[1])*ridge,
                                      -zc.T @ yc / (len(y)-1)).tolist())
    return result


def estimate(pool, co):
    seats = []
    for (y, z), beta in zip(arrays(pool), co):
        x = y + z @ np.asarray(beta)
        var = float(x.var(ddof=1))
        seats.append(dict(n=len(x), win_percent=float(x.mean()*100),
                          variance=var, se_percent=100*math.sqrt(var/len(x))))
    mean = sum(s["win_percent"] for s in seats)/2
    se = math.sqrt(sum(s["se_percent"]**2 for s in seats))/2
    return dict(seats=seats, balanced_win_percent=mean, half_width_pp=1.96*se,
                ci95=[mean-1.96*se, mean+1.96*se], coefficients=co)


def combine(pools):
    assert len({tuple(p["control_names"]) for p in pools}) == 1
    return dict(scores=[sum((p["scores"][s] for p in pools), []) for s in (0, 1)],
                controls=[sum((p["controls"][s] for p in pools), []) for s in (0, 1)],
                control_names=pools[0]["control_names"])


def plot_report(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    ax = axes[0]
    for name, colour in (("A11", "#147d92"), ("B05", "#ce6b20")):
        p = out["current"][name]["cost_projection"]
        ax.plot([r["minutes"] for r in p], [r["ci_half_width_pp"] for r in p],
                "--o", color=colour, label=name+" (projection)", markersize=4)
        ax.scatter(p[0]["minutes"], p[0]["ci_half_width_pp"], s=60, color=colour, zorder=3)
        for r in p:
            ax.annotate(str(r["n_per_seat"]), (r["minutes"],r["ci_half_width_pp"]),
                        xytext=(4,5), textcoords="offset points", fontsize=8, color=colour)
    ax.set(xlabel="Total evaluation time (GPU minutes)", ylabel="95% CI half-width (percentage points)",
           title="More trajectories, one opening pass")
    ax.xaxis.set_major_locator(MultipleLocator(50)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(.1)); ax.yaxis.set_minor_locator(MultipleLocator(.025))
    ax.grid(which="major",alpha=.3); ax.grid(which="minor",alpha=.12); ax.legend(fontsize=8)
    ax.text(.98,.98,"Filled first point: measured128/seat\nLabels: trajectories per seat\nDashed: constant-variance, linear-cost projection",
            transform=ax.transAxes,ha="right",va="top",fontsize=8)
    ax = axes[1]
    rows = out["nested_rollout_noise_diagnostic"]["projections_at_512_trajectories_per_seat"]
    bars=ax.bar(["1,024\nmeasured", "4,096\nprojected", "16,384\nprojected"],
                [r["projected_half_width_pp"] for r in rows],color=["#147d92", "#8bbfc9", "#b9d9df"],width=.6)
    for bar, row in zip(bars, rows):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.004,
                f"{row['projected_half_width_pp']:.3f} pp",ha="center",fontsize=10)
    ax.set(ylim=(0,.27), ylabel="95% CI half-width (percentage points)",
           xlabel="Cheap baseline rollouts per candidate action",title="Less noise in the scoring baseline")
    ax.yaxis.set_major_locator(MultipleLocator(.05)); ax.yaxis.set_minor_locator(MultipleLocator(.01))
    ax.grid(axis="y",which="major",alpha=.25); ax.grid(axis="y",which="minor",alpha=.1); ax.set_axisbelow(True)
    ax.text(.98,.98,"Historical L030 vs H074\nSame512 trajectories/seat\nFixed coefficients; rollout-noise model",
            transform=ax.transAxes,ha="right",va="top",fontsize=8)
    fig.suptitle("Frozen-policy evaluation: measured inputs and precision projections",fontsize=13,fontweight="bold")
    path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170); plt.close(fig)


def main(a):
    root = Path(a.root)
    prior = read("artifacts/pbs_rollout_control_eval_20261110/results.json")
    methods = prior["methods"]
    original = methods["combined_1024"]["coefficients"]
    rollout = [[0., 0., float(v[0])] for v in methods["rollout_1024"]["coefficients"]]
    settings = {"raw": [[0., 0., 0.]]*2,
                "frozen_combined": original,
                "frozen_rollout_only": rollout,
                "unit_rollout": [[0., 0., 1.]]*2}
    paths = {"A09": root/"A/A09_pool.json", "A11": root/"A/A11_pool.json",
             "B03": root/"B/B03_pool.json", "B05": root/"B/B05_pool.json"}
    pools = {k: read(p) for k, p in paths.items()}
    out = dict(scope="Saved-data retrospective audit; no new matches or fitting on scored rows",
               input_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
               current={}, independent_transfers={}, historical_rollout_counts={})
    for name, pool in pools.items():
        assert pool["control_names"] == ["neural", "call", "hybrid_rollout_1024"]
        row = {k: estimate(pool, co) for k, co in settings.items()}
        base = row["frozen_combined"]
        assert np.allclose([s["win_percent"] for s in base["seats"]],
                           [s["win_percent"] for s in pool["seats"]],atol=1e-9,rtol=0)
        for result in row.values():
            result["variance_ratio_vs_frozen"] = (base["half_width_pp"]/result["half_width_pp"])**2
        sigmas = [math.sqrt(s["variance"]) for s in base["seats"]]
        row["seat_allocation_equal_cost"] = dict(
            fraction_p1=sigmas[0]/sum(sigmas),
            ideal_variance_reduction=2*sum(s*s for s in sigmas)/(sum(sigmas)**2),
            note="Oracle allocation from these observed variances; choose prospective counts using a pilot")
        opening, rest = pool["opening_seconds"], pool["seconds"]-pool["opening_seconds"]
        n = pool["games_per_seat"]
        row["cost_projection"] = [dict(n_per_seat=m, minutes=(opening+rest*m/n)/60,
            ci_half_width_pp=base["half_width_pp"]*math.sqrt(n/m)) for m in (128, 256, 512, 1024)]
        row["measured"] = dict(seconds=pool["seconds"], opening_seconds=opening,
                               control_seconds=pool["extra_control_stats"]["seconds"], seed=pool["seed"])
        out["current"][name] = row
    for src, dst in (("A09", "A11"), ("B03", "B05")):
        assert pools[src]["seed"] != pools[dst]["seed"]
        co = coefficients(pools[src])
        result = estimate(pools[dst], co)
        result["variance_ratio_vs_frozen"] = (out["current"][dst]["frozen_combined"]["half_width_pp"]/result["half_width_pp"])**2
        out["independent_transfers"][src+"_to_"+dst] = result
    legacy = sorted((root/"legacy").glob("confirmation_*.json"))
    if len(legacy) == 4:
        data = combine([read(p) for p in legacy])
        for name, config in methods.items():
            ix = config["columns"]
            reduced = dict(scores=data["scores"], controls=[np.asarray(z)[:, ix].tolist() for z in data["controls"]])
            # Pad to three columns for the common estimate routine.
            for s in (0, 1):
                z = np.asarray(reduced["controls"][s]); reduced["controls"][s] = np.pad(z, ((0, 0),(0, 3-z.shape[1]))).tolist()
            co = [list(c)+[0.]*(3-len(c)) for c in config["coefficients"]]
            out["historical_rollout_counts"][name] = estimate(reduced, co)
        names = data["control_names"]
        noise = []
        total = []
        for seat in (0, 1):
            z = np.asarray(data["controls"][seat])
            ix = methods["combined_1024"]["columns"]
            beta = np.asarray(original[seat])
            corrected = np.asarray(data["scores"][seat]) + z[:, ix] @ beta
            variance = float(corrected.var(ddof=1)); total.append(variance)
            row = dict(total_variance=variance, estimates={})
            for m in (64, 256):
                diff = z[:, names.index(f"hybrid_rollout_{m}")] - z[:, names.index("hybrid_rollout_1024")]
                estimate_noise = float(diff.var(ddof=1)/(1024/m-1)*beta[-1]**2)
                row["estimates"][str(m)] = dict(noise_variance_at_1024=estimate_noise,
                    estimated_fraction=estimate_noise/variance)
            noise.append(row)
        out["nested_rollout_noise_diagnostic"] = dict(
            assumption="Nested conditionally IID rollout samples; same actual trajectories and fixed coefficients",
            formula="Var(C_m-C_1024)/(1024/m-1) estimates 1024-rollout Monte Carlo noise; multiply by coefficient squared",
            seats=noise,
            warning="Retrospective noisy component estimates; not new production performance or a guarantee on current policies")
        baseline_n = len(data["scores"][0])
        projections = []
        noise_v = [r["estimates"]["256"]["noise_variance_at_1024"] for r in noise]
        for n in (1024, 4096, 16384):
            vs = [v-q*(1-1024/n) for v, q in zip(total, noise_v)]
            projections.append(dict(rollouts=n, variance_nonnegative=all(v>=0 for v in vs),
                projected_half_width_pp=98*math.sqrt(sum(vs)/baseline_n) if all(v>=0 for v in vs) else None))
        out["nested_rollout_noise_diagnostic"]["projections_at_512_trajectories_per_seat"] = projections
        assert abs(out["historical_rollout_counts"]["combined_1024"]["half_width_pp"]-
                   prior["confirmation"]["combined_1024"]["balanced_half_width_pp"]) < 1e-12
    (root/"precision_analysis.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    if a.figure:
        plot_report(out,Path(a.figure))
    compact = {k: dict(half_width_pp={m: v[m]["half_width_pp"] for m in settings},
                      seat_allocation=v["seat_allocation_equal_cost"], costs=v["cost_projection"])
               for k, v in out["current"].items()}
    print(json.dumps(dict(current=compact, transfers=out["independent_transfers"],
                         noise=out.get("nested_rollout_noise_diagnostic")), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts/pbs_pairwise_plan_20261113")
    parser.add_argument("--figure")
    main(parser.parse_args())
