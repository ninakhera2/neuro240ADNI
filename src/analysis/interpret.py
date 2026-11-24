"""Interpretability for the connectivity models (strictest deconfounding: scanner + protocol + FD + age + sex).

1. Haufe activation patterns (Haufe et al., 2014, NeuroImage) for the FC ridge (CDR-SB) and logistic (CN vs AD)
   models: raw weights of a multivariate model on 19,900 correlated edges are not interpretable, so for each outer
   fold we report corr(edge_j, model output) on the training subjects, then average over folds.
   Sign consistency = fraction of folds agreeing with the mean sign.
2. Network summary: mean pattern within each pair of Yeo-7 networks (7 x 7).
3. Hypothesis test: per-subject mean FC of each network pair vs CDR-SB, partial correlation controlling for the
   confounds, Benjamini-Hochberg FDR over the 28 pairs; plus CN vs AD difference.
By default each subject's global (mean) FC is also treated as a confound: alone it predicts nothing (CDR-SB r 0.06,
CN-AD AUC 0.48) and removing it leaves model performance unchanged, so results describe the RELATIVE pattern.
4. Region importance: sum of |pattern| over each region's edges.

Usage (repo root):  python -m src.analysis.interpret
Outputs: outputs/interpret/*.csv and outputs/figures/*.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.features.connectivity import NETWORKS
from src.models.confound_check import Residualize, load_confounds, model_for

# reference palette (dataviz skill): diverging blue <-> gray <-> red; categorical slots in fixed order
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#8f1f1f"])
DX_COLORS = {"CN": "#2a78d6", "MCI": "#eb6834", "AD": "#1baf7a"}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
NET_NAMES = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attn.", "SalVentAttn": "Salience/VA",
             "Limbic": "Limbic", "Cont": "Control", "Default": "Default mode"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})


def haufe_patterns(X, y, folds, task, n_conf):
    """Per-fold corr(training feature, training model output); returns (mean pattern, sign consistency)."""
    pats = []
    for k in np.unique(folds):
        tr = folds != k
        m = model_for(task, n_conf).fit(X[tr], y[tr])
        Xr = m.steps[0][1].transform(X[tr]) if n_conf else X[tr]
        out = m.decision_function(X[tr]) if task != "cdrsb" else m.predict(X[tr])
        if task != "cdrsb" and m.classes_[1] != "AD":          # sklearn orders classes alphabetically: make + = AD
            out = -out
        Xc, oc = Xr - Xr.mean(0), out - out.mean()
        pats.append((Xc * oc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((oc ** 2).sum()) + 1e-12))
    pats = np.array(pats)
    mean = pats.mean(0)
    return mean, (np.sign(pats) == np.sign(mean)).mean(0)


def network_matrix(edge_values, iu, net_idx, n_net=7):
    M, C = np.zeros((n_net, n_net)), np.zeros((n_net, n_net))
    for v, i, j in zip(edge_values, *iu):
        a, b = sorted((net_idx[i], net_idx[j]))
        M[a, b] += v; C[a, b] += 1
    M = M / np.maximum(C, 1)
    return M + np.triu(M, 1).T


def partial_corr(x, y, Z):
    """Pearson r between x and y after regressing out Z (with intercept); p, 95% CI with df = n - 2 - k."""
    Z1 = np.column_stack([np.ones(len(x)), Z])
    rx = x - Z1 @ np.linalg.lstsq(Z1, x, rcond=None)[0]
    ry = y - Z1 @ np.linalg.lstsq(Z1, y, rcond=None)[0]
    r = np.corrcoef(rx, ry)[0, 1]
    df = len(x) - 2 - Z.shape[1]
    p = 2 * stats.t.sf(abs(r * np.sqrt(df / (1 - r ** 2))), df)
    se = 1 / np.sqrt(len(x) - 3 - Z.shape[1])
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) * se)
    return r, p, lo, hi


def heatmaps(mats, titles, path):
    vmax = max(np.abs(m).max() for m in mats)
    fig, axes = plt.subplots(1, len(mats), figsize=(5.2 * len(mats) + 0.8, 4.8), constrained_layout=True)
    labels = [NET_NAMES[n] for n in NETWORKS]
    for ax, M, t in zip(np.atleast_1d(axes), mats, titles):
        M = np.where(np.tril(np.ones_like(M, bool)), M, np.nan)          # lower triangle only (symmetric)
        im = ax.imshow(M, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(7), labels, rotation=45, ha="right"); ax.set_yticks(range(7), labels)
        ax.set_title(t, loc="left", fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        for i in range(7):
            for j in range(i + 1):
                if abs(M[i, j]) >= 0.5 * vmax:                            # label only the strongest cells
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(M[i, j]) > 0.75 * vmax else INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("mean activation pattern (r with model output)\nred = stronger FC → higher severity / AD")
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--folds", default="outputs/full117/predictions.csv")
    ap.add_argument("--roi_dir", default="data/derivatives/roi_v2")
    ap.add_argument("--out", default="outputs/interpret")
    ap.add_argument("--fig_dir", default="outputs/figures")
    ap.add_argument("--top_edges", type=int, default=40)
    ap.add_argument("--no_global", dest="adjust_global", action="store_false",
                    help="do NOT treat each subject's mean FC as a confound (default: adjust for it)")
    a = ap.parse_args()
    out, figs = Path(a.out), Path(a.fig_dir)
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)

    co = pd.read_csv(a.cohort).set_index("Subject")
    folds = pd.read_csv(a.folds).set_index("Subject").fold.loc[co.index].to_numpy()
    _, design = load_confounds(co.index.tolist())
    Z = np.column_stack([design.to_numpy(float), co.Age.values, (co.Sex == "F").astype(float).values])
    info = pd.read_csv(Path(a.roi_dir) / "schaefer200_info.csv")
    net_idx = info.network.map({n: i for i, n in enumerate(NETWORKS)}).to_numpy()
    fc = np.load(Path(a.roi_dir) / "schaefer200_fc.npz")["fc"]
    iu = np.triu_indices(200, 1)
    E = fc[:, iu[0], iu[1]]
    if a.adjust_global:   # global (mean) FC alone predicts nothing, so analyse the RELATIVE connectivity pattern
        Z = np.column_stack([Z, E.mean(1)])
    X = np.column_stack([E, Z]); nc = Z.shape[1]

    # 1) Haufe patterns
    cnad = co.DX.isin(["CN", "AD"]).values
    pat_sev, cons_sev = haufe_patterns(X, co.CDRSB.values, folds, "cdrsb", nc)
    pat_ad, cons_ad = haufe_patterns(X[cnad], co.DX.values[cnad], folds[cnad], "cn_ad", nc)
    edges = pd.DataFrame({"region_i": info.region.values[iu[0]], "region_j": info.region.values[iu[1]],
                          "net_i": info.network.values[iu[0]], "net_j": info.network.values[iu[1]],
                          "pattern_cdrsb": pat_sev, "consistency_cdrsb": cons_sev,
                          "pattern_cn_ad": pat_ad, "consistency_cn_ad": cons_ad})
    edges.reindex(edges.pattern_cdrsb.abs().sort_values(ascending=False).index).to_csv(out / "edge_patterns.csv", index=False)
    print(f"patterns: CDR-SB vs CN-AD agreement r = {np.corrcoef(pat_sev, pat_ad)[0, 1]:.2f}; "
          f"edges with 5/5 fold sign consistency: {np.mean(cons_sev == 1):.0%} (CDR-SB), {np.mean(cons_ad == 1):.0%} (CN-AD)")

    # 2) network summary
    Ms, Ma = network_matrix(pat_sev, iu, net_idx), network_matrix(pat_ad, iu, net_idx)
    pd.DataFrame(Ms, NETWORKS, NETWORKS).to_csv(out / "network_pattern_cdrsb.csv")
    pd.DataFrame(Ma, NETWORKS, NETWORKS).to_csv(out / "network_pattern_cn_ad.csv")
    heatmaps([Ms, Ma], ["Predicting CDR-SB (ridge)", "Predicting AD vs CN (logistic)"], figs / "network_patterns.png")

    # 3) hypothesis test: network-pair mean FC vs CDR-SB (partial r | confounds), FDR
    rows = []
    for a_ in range(7):
        for b in range(a_, 7):
            m = ((net_idx[iu[0]] == a_) & (net_idx[iu[1]] == b)) | ((net_idx[iu[0]] == b) & (net_idx[iu[1]] == a_))
            v = E[:, m].mean(1)
            r, p, lo, hi = partial_corr(v, co.CDRSB.values, Z)
            # CN vs AD: difference in confound-adjusted FC (residuals), Welch t-test
            Z1 = np.column_stack([np.ones(len(v)), Z])
            res = v - Z1 @ np.linalg.lstsq(Z1, v, rcond=None)[0]
            t, p_ad = stats.ttest_ind(res[co.DX.values == "AD"], res[co.DX.values == "CN"], equal_var=False)
            rows.append({"net_a": NETWORKS[a_], "net_b": NETWORKS[b], "n_edges": int(m.sum()),
                         "partial_r_cdrsb": r, "ci_lo": lo, "ci_hi": hi, "p": p, "t_AD_vs_CN": t, "p_AD_vs_CN": p_ad})
    nt = pd.DataFrame(rows)
    nt["q_fdr"] = multipletests(nt.p, method="fdr_bh")[1]
    nt["q_fdr_AD_vs_CN"] = multipletests(nt.p_AD_vs_CN, method="fdr_bh")[1]
    nt = nt.sort_values("partial_r_cdrsb")
    nt.to_csv(out / "network_pair_tests.csv", index=False)
    print("\nNetwork-pair FC vs CDR-SB (partial r | scanner, protocol, FD, age, sex" + (", global FC" if a.adjust_global else "")
          + "), FDR over 28 pairs:")
    print(nt[["net_a", "net_b", "partial_r_cdrsb", "p", "q_fdr", "t_AD_vs_CN", "q_fdr_AD_vs_CN"]].round(3).to_string(index=False))

    # dot plot with CIs
    fig, ax = plt.subplots(figsize=(6.4, 7.2), constrained_layout=True)
    lab = [f"{NET_NAMES[x]} – {NET_NAMES[y]}" if x != y else f"{NET_NAMES[x]} (within)" for x, y in zip(nt.net_a, nt.net_b)]
    yy = np.arange(len(nt))
    ax.axvline(0, color=INK2, lw=1)
    ax.hlines(yy, nt.ci_lo, nt.ci_hi, color="#9b9a93", lw=2)
    sig = nt.q_fdr.values < 0.05
    ax.scatter(nt.partial_r_cdrsb[~sig], yy[~sig], s=46, facecolor=SURFACE, edgecolor="#2a78d6", lw=2, zorder=3,
               label="not significant (FDR q ≥ .05)")
    ax.scatter(nt.partial_r_cdrsb[sig], yy[sig], s=46, color="#2a78d6", edgecolor=SURFACE, lw=2, zorder=3,
               label="FDR q < .05")
    ax.set_yticks(yy, lab, fontsize=8.5)
    ax.set_xlabel("partial r with CDR-SB (95% CI)\ncontrolling scanner, protocol, motion, age, sex"
                  + (", global FC" if a.adjust_global else ""))
    ax.set_title("Network connectivity vs. dementia severity", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(axis="x", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    fig.savefig(figs / "network_pair_cdrsb.png", dpi=200); plt.close(fig)

    # 4) region importance + glass-brain figures
    imp = np.zeros(200)
    np.add.at(imp, iu[0], np.abs(pat_sev)); np.add.at(imp, iu[1], np.abs(pat_sev))
    reg = info.assign(importance_cdrsb=imp / 199).sort_values("importance_cdrsb", ascending=False)
    reg.to_csv(out / "region_importance.csv", index=False)

    from nilearn import plotting
    coords = info[["x", "y", "z"]].to_numpy()
    top = np.argsort(-np.abs(pat_sev))[:a.top_edges]
    A = np.zeros((200, 200))
    A[iu[0][top], iu[1][top]] = pat_sev[top]; A = A + A.T
    lim = np.abs(pat_sev[top]).max()
    deg = (A != 0).sum(1)
    disp = plotting.plot_connectome(A, coords, edge_cmap=DIVERGING, edge_vmin=-lim, edge_vmax=lim,
                                    node_size=np.where(deg > 0, 10 + 12 * deg, 0), node_color="#52514e",
                                    colorbar=True, display_mode="lzr",
                                    title=f"Top {a.top_edges} edges, CDR-SB pattern (red = higher FC → worse)")
    disp.savefig(figs / "connectome_top_edges.png", dpi=200); disp.close()
    top_r = reg.head(20).index
    disp = plotting.plot_markers(imp[top_r] / 199, coords[top_r], node_cmap="Blues", display_mode="lzr",
                                 title="20 most important regions (CDR-SB model)")
    disp.savefig(figs / "region_importance.png", dpi=200); disp.close()
    print("\nTop 10 regions:\n" + reg.head(10)[["region", "network", "importance_cdrsb"]].round(4).to_string(index=False))

    # scatter for the strongest network pair
    best = nt.iloc[np.argmax(np.abs(nt.partial_r_cdrsb.values))]
    ia, ib = NETWORKS.index(best.net_a), NETWORKS.index(best.net_b)
    m = ((net_idx[iu[0]] == ia) & (net_idx[iu[1]] == ib)) | ((net_idx[iu[0]] == ib) & (net_idx[iu[1]] == ia))
    v = E[:, m].mean(1)
    Z1 = np.column_stack([np.ones(len(v)), Z])
    vres = v - Z1 @ np.linalg.lstsq(Z1, v, rcond=None)[0] + v.mean()
    fig, ax = plt.subplots(figsize=(5.6, 4.4), constrained_layout=True)
    for dx in ["CN", "MCI", "AD"]:
        s = co.DX.values == dx
        ax.scatter(vres[s], co.CDRSB.values[s], s=40, color=DX_COLORS[dx], edgecolor=SURFACE, lw=1.5, label=dx, zorder=3)
    ax.set_xlabel(f"{NET_NAMES[best.net_a]} – {NET_NAMES[best.net_b]} FC (Fisher z, confound-adjusted)")
    ax.set_ylabel("CDR-SB")
    qtxt = "q < .001" if best.q_fdr < 0.001 else f"q = {best.q_fdr:.3f}"
    ax.set_title(f"Strongest network pair: partial r = {best.partial_r_cdrsb:.2f}, FDR {qtxt}", loc="left", fontsize=11)
    ax.legend(frameon=False, title="Diagnosis")
    ax.grid(color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    fig.savefig(figs / "strongest_network_pair_scatter.png", dpi=200); plt.close(fig)
    print(f"\nSaved tables to {out}/ and figures to {figs}/")


if __name__ == "__main__":
    main()
