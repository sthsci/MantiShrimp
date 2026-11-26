"""Turn four completed SMC evidence estimates per tile into categorical model maps."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from infer_models import MODELS, completion_record, infer_folder, load_infer, time_label
from prepare_counts import AXES, json_file, sha

COLORS = {"homo":"#85a993", "Z2P":"#f7c435", "Dis2P":"#c75a1b", "hetero3":"#92C4E9",
          "tie":"#796982", "missing":"#e8e8e8"}


def collect(output, partial=False):
    raw = (output/"plan.json").read_bytes()
    plan, signature = json.loads(raw), sha(raw)
    evidence, winners, missing = [], [], []
    for p in plan["points"]:
        for t in plan["times"]:
            folder = infer_folder(output, p["point"], t)
            if any(not completion_record(folder/m).is_file() for m in MODELS):
                missing.append((p["point"], t))
                continue
            inferences = [load_infer(folder/m, signature, p["point"], t, m) for m in MODELS]
            if any((f["n"], f["kills"], f["zero_killers"]) !=
                   (p["n"], inferences[0]["kills"], inferences[0]["zero_killers"]) for f in inferences):
                raise ValueError(f"Models used different observations: {folder}")
            inferences.sort(key=lambda f:-f["logml"])
            first, second = inferences[:2]
            gap = (first["logml"]-second["logml"])/np.log(10.)
            shared = {k:p[k] for k in ("point", *AXES)}
            shared.update(time_min=t, n=p["n"], kills=first["kills"], zero_killers=first["zero_killers"])
            winners.append(dict(**shared, winner=first["model"] if gap > 0 else "tie",
                                runner_up=second["model"], log10_bf_vs_runner_up=gap, bf_below_3=bool(gap < np.log10(3))))
            for f in inferences:
                vals = f["chain_logml"]
                evidence.append(dict(**shared, model=f["model"], logml=f["logml"],
                                     log10_bf_to_best=(f["logml"]-first["logml"])/np.log(10.),
                                     logml_chain_se=np.std(vals,ddof=1)/np.sqrt(len(vals)) if len(vals)>1 else float("nan"),
                                     seed=str(f["seed"]), seconds=f["seconds"]))
    if missing and not partial:
        raise ValueError(f"{len(missing)} condition/time comparisons unfinished; first is {missing[0]}. "
                         "Wait or explicitly request --partial.")
    if not winners:
        raise ValueError("No complete four-model comparisons yet.")
    return plan, pd.DataFrame(winners), pd.DataFrame(evidence)


def render(output, partial=False):
    plan, winners, evidence = collect(output, partial)
    dest = output/("maps_partial" if partial else "maps")
    dest.mkdir(exist_ok=True)
    winners.to_csv(dest/"best_models.csv", index=False)
    evidence.to_csv(dest/"model_evidence.csv", index=False)
    draw_maps(plan, winners, dest)
    json_file(dest/"finished.json", dict(comparisons=len(winners), inferences=len(evidence), times=plan["times"], partial=partial))
    print(f"{len(winners)} comparisons: {dest}", flush=True)
    return dest


def draw_maps(plan, winners, dest, prefix=""):
    axes = {k:sorted({p[k] for p in plan["points"]}) for k in AXES}
    xs, ys, facets = (axes[k] for k in AXES)
    cats = list(COLORS)
    cmap = ListedColormap(list(COLORS.values()))
    norm = BoundaryNorm(np.arange(len(cats)+1)-0.5, len(cats))
    handles = [Patch(facecolor=c, edgecolor="0.4", lw=.5, label=m) for m,c in COLORS.items()]
    handles.append(Line2D([],[], marker="o", ms=4, markerfacecolor="none", color="#222222", ls="", label="BF < 3 vs runner-up"))
    cols = min(5, len(facets))
    rows = math.ceil(len(facets)/cols)
    with PdfPages(dest/f"{prefix}model_maps.pdf", metadata={"Title":"Migration sweep: best-supported kill-count models"}) as pdf:
        for t in plan["times"]:
            selected = winners[winners.time_min == t]
            fig, axs = plt.subplots(rows, cols, squeeze=False, sharex=True, sharey=True,
                                    figsize=(max(7.4, 3.1*cols+.6), 3.1*rows+1.6))
            for ax, r in zip(axs.flat, facets):
                mat = np.full((len(ys),len(xs)), cats.index("missing"), dtype=int)
                for cell in selected[selected.sigma_r==r].itertuples():
                    x,y = xs.index(cell.alpha), ys.index(cell.sigma_mu)
                    mat[y,x] = cats.index(cell.winner)
                    if cell.bf_below_3 and cell.winner != "tie":
                        ax.plot(x,y,"o",ms=3,mfc="none",mec="#222222",mew=.7)
                ax.imshow(mat, cmap=cmap, norm=norm, origin="lower", interpolation="none", aspect="auto")
                ax.set_title(rf"$\sigma_r = {r:g}$", fontsize=11)
                ax.set_xticks(range(len(xs)),[f"{v:g}" for v in xs], rotation=55, ha="right", fontsize=8)
                ax.set_yticks(range(len(ys)),[f"{v:g}" for v in ys], fontsize=8)
                ax.tick_params(length=2)
            for ax in list(axs.flat)[len(facets):]:
                ax.set_visible(False)
            fig.supxlabel(r"Killer polarity decay $\alpha$", y=.09, fontsize=11)
            fig.supylabel(r"Killer polarity noise $\sigma_{\mu}$", x=.012, fontsize=11)
            fig.suptitle(f"Migration sweep: best-supported kill-count model at {t:g} min\n{len(selected):,} of {len(plan['points']):,} sampled points"
                         + (" (subset)" if len(plan["points"]) != 1000 else ""), fontsize=13)
            fig.legend(handles=handles, loc="lower center", ncol=min(7, max(4, cols+2)), frameon=False, fontsize=8)
            fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.87, wspace=.18, hspace=.24)
            pdf.savefig(fig)
            fig.savefig(dest/f"{prefix}models_{time_label(t)}min.png", dpi=300)
            plt.close(fig)


def label_download(output):
    maps = output/"maps"
    plan = json.loads((output/"plan.json").read_text())
    finished = json.loads((maps/"finished.json").read_text())
    if "inferences" not in finished and "fits" in finished:
        finished["inferences"] = finished.pop("fits")  # Historical map export.
    winners = pd.read_csv(maps/"best_models.csv")
    expected = {(p["point"], *(p[k] for k in AXES), t) for p in plan["points"] for t in plan["times"]}
    actual = set(winners[["point", *AXES, "time_min"]].itertuples(index=False, name=None))
    if (actual != expected or len(winners) != len(expected) or finished != dict(
            comparisons=len(expected), inferences=len(MODELS)*len(expected), times=plan["times"], partial=False)):
        raise ValueError("Downloaded maps are incomplete or do not match the analysis plan.")
    draw_maps(plan, winners, output, prefix="migration_sweep_")
    print(f"Labeled figures: {output/'migration_sweep_model_maps.pdf'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Analysis folder with plan.json")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--label-download", action="store_true", help="Draw labeled local figures from the downloaded final maps and plan")
    args = parser.parse_args()
    if args.label_download:
        label_download(args.output)
    else:
        render(args.output, args.partial)
