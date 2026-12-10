import pandas as pd, numpy as np, json, glob, os
from scipy.stats import ttest_rel, wilcoxon, t as tdist
R = pd.read_csv("results_v2/runs.csv"); G = pd.read_csv("results_v2/generators.csv")
print("units", R.groupby(["fraction"]).seed.nunique().to_dict(), "rows", len(R))
pd.set_option("display.width", 200)
# synthetic : real ratio
print(R.groupby(["fraction", "condition"])[["n_labelled", "n_real_balanced", "n_synth", "steps"]].first())
# Table: means
cols = ["test_acc", "test_macro_f1", "test_macro_auc", "test_ece"]
T = R.groupby(["fraction", "condition"])[cols].agg(["mean", "std"]).round(4); print(T)
# per-class F1
pc = [c for c in R.columns if c.startswith("test_f1_")]
print(R.groupby(["fraction", "condition"])[pc].mean().round(3))
# paired tests, recomputed, Holm over 12 (accuracy) and also for macro-F1
def tests(metric):
    rows = []
    for f in sorted(R.fraction.unique()):
        P = R[R.fraction == f].pivot(index="seed", columns="condition", values=metric)
        for a, b in [("+Quantum", "Real-only"), ("+Classical", "Real-only"), ("+Quantum", "+Classical")]:
            d = P[a] - P[b]; n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = tdist.ppf(0.975, n - 1)
            rows.append(dict(metric=metric, fraction=f, comparison=f"{a} vs {b}", mean_diff=m, ci_low=m - q * se, ci_high=m + q * se,
                             t_p=ttest_rel(P[a], P[b]).pvalue, w_p=wilcoxon(P[a], P[b]).pvalue if (d != 0).any() else 1.0,
                             wins=f"{int((d > 0).sum())}/{n}"))
    D = pd.DataFrame(rows).sort_values("t_p"); k = len(D)
    adj = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * D.t_p.values)); D["holm_p"] = adj
    return D.sort_values(["fraction", "comparison"])
A = tests("test_acc"); F1 = tests("test_macro_f1"); E = tests("test_ece")
print(A.round(4).to_string()); print(F1[["fraction", "comparison", "mean_diff", "t_p", "holm_p"]].round(4).to_string())
print(E[["fraction", "comparison", "mean_diff", "t_p", "holm_p"]].round(4).to_string())
# compare with notebook's paired_tests.csv
PT = pd.read_csv("results_v2/paired_tests.csv"); print("notebook paired_tests cols:", list(PT.columns)); print(PT.round(4).head(12).to_string())
# generators: quantum vs classical paired
Gs = []
for f in sorted(G.fraction.unique()):
    P = G[G.fraction == f].pivot(index="seed", columns="generator")
    for met in ["pixel_std", "global_ssim", "latent_nn_dist", "class_fidelity", "gan_seconds", "vae_seconds"]:
        q, c = P[met]["+Quantum"], P[met]["+Classical"]; d = q - c
        Gs.append(dict(fraction=f, metric=met, quantum=q.mean(), q_sd=q.std(), classical=c.mean(), c_sd=c.std(), diff=d.mean(),
                       t_p=ttest_rel(q, c).pvalue, q_lower=f"{int((d < 0).sum())}/5"))
Gs = pd.DataFrame(Gs); print(Gs.round(4).to_string())
# pooled over fractions: mean diff per comparison (seed x fraction = 20 pairs), mixed-free simple
for comp in A.comparison.unique():
    sub = []
    for f in sorted(R.fraction.unique()):
        P = R[R.fraction == f].pivot(index="seed", columns="condition", values="test_acc"); a, b = comp.split(" vs ")
        sub += list(P[a] - P[b])
    sub = np.array(sub); print("pooled", comp, "mean", round(sub.mean(), 4), "wins", (sub > 0).sum(), "/20")
os.makedirs("analysis_v2/tables", exist_ok=True)
T.to_csv("analysis_v2/tables/summary_metrics.csv"); A.to_csv("analysis_v2/tables/paired_acc.csv", index=False); F1.to_csv("analysis_v2/tables/paired_f1.csv", index=False)
E.to_csv("analysis_v2/tables/paired_ece.csv", index=False); Gs.to_csv("analysis_v2/tables/generators_paired.csv", index=False)
R.groupby(["fraction", "condition"])[pc].agg(["mean", "std"]).round(4).to_csv("analysis_v2/tables/per_class_f1.csv")
