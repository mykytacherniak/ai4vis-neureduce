"""Slide-size views. Numerical annotations are computed from the notebook results."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from instrumentation import HERE, trace
from order_validation import interval

GREEN = "#006d77"
ORANGE = "#ae451e"
INK = "#223547"


def finish(fig, name):
    fig.savefig(HERE/"figures"/name,dpi=180,bbox_inches="tight",facecolor="white")
    plt.show()


def order_figure(retained, failed):
    fig,axes = plt.subplots(1,2,figsize=(10.8,4.1),layout="constrained")
    per_source = [frame.groupby("row").mean() for frame in (retained,failed)]
    for frame,label,color in zip(per_source,["Stayed correct","Failed"],[GREEN,ORANGE]):
        axes[0].plot(range(5),frame.mean(),marker="o",lw=2.6,label=label,color=color)
    axes[0].set(xticks=range(5),xticklabels=["Token","+ position","Layer 1","Layer 2","Layer 3"],
                ylabel="Cosine to the original",title="Equally severe rewrites of the same input")
    axes[0].legend(frameon=False)
    gap = (per_source[0]-per_source[1]).cos_4
    mean,lo,hi = interval(gap)
    axes[1].hist(gap,bins=18,color="#83a9b4",edgecolor="white")
    axes[1].axvline(0,ls="--",color="0.4")
    axes[1].axvline(mean,color=INK,lw=2)
    axes[1].set(title=f"Mean gap {mean:+.3f}  ·  95% CI [{lo:.3f}, {hi:.3f}]",
                xlabel="Final-layer cosine, correct minus failed",ylabel="Original expressions")
    fig.suptitle(f"Does term order still matter after matching the move?  ·  {len(gap)} sources",
                 fontsize=14,weight="bold")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    finish(fig,"presentation_order.png")


def emission_figure(model, sv, tv, selected, patch, layer, head):
    base = patch[patch.condition.eq("Unpatched")].set_index("row").p_x
    row = (base-base.median()).abs().idxmin()
    r = selected.set_index("row").loc[row]
    step = len(r.prefix)
    traces = [trace(model,sv,tv,expr) for expr in (r.src,r.recipient)]
    weights = [t.cross[layer,head,step] for t in traces]
    scale = max(w.max() for w in weights)
    fig,axes = plt.subplots(2,1,figsize=(max(9,len(r.src)*.25),3.7),layout="constrained")
    for ax,t,w,title,var in zip(axes,traces,weights,
                                ["Original   ·   expected x, emitted x","Renamed   ·   expected a, emitted x"],
                                ["x","a"]):
        assert t.emitted[step]=="x" and "".join(t.emitted[:step])==r.prefix
        im = ax.imshow(w[None],vmin=0,vmax=scale,cmap="Blues",aspect="auto",interpolation="nearest")
        labels = [{"<sos>":"S","<eos>":"E"}.get(ch,ch) for ch in t.source]
        ax.set(yticks=[],xticks=range(len(labels)),xticklabels=labels,title=title)
        ax.tick_params(length=0)
        for label in ax.get_xticklabels():
            if label.get_text()==var:
                label.set(color=ORANGE,weight="bold")
    fig.colorbar(im,ax=axes,label="Attention weight",shrink=.74)
    axes[1].set_xlabel("Input position  ·  orange marks the corresponding input name; S and E mark boundaries")
    prefix = r.prefix if r.prefix else "(empty)"
    fig.suptitle(f"An absent x at the same decoder prefix  ·  {prefix}\n"
                 f"Test row {row}  |  decoder layer {layer+1}, head {head+1}",fontsize=14)
    finish(fig,"presentation_emission.png")
    return int(row)


def patch_figure(patch):
    order = ["Unpatched","Original x states at a","Donor at a","Equal norm at nonletters",
             "Equal norm at a","Donor outside a","Full donor"]
    labels = ["Renamed input","Original x states at a sites","Donor at a sites",
              "Equal dose · nonletters","Equal dose · a sites","Donor everywhere except a","Full donor"]
    rates = patch.groupby("condition")[["p_a","p_x"]].mean().loc[order]
    odds = patch.pivot(index="row",columns="condition",values="log_odds")
    fig,axes = plt.subplots(1,2,figsize=(10.7,4.9),sharey=True,layout="constrained")
    y = np.arange(len(order))
    for key,dy,color,text,marker in [("p_a",-.12,GREEN,"Expected a","o"),("p_x",.12,ORANGE,"Old x","s")]:
        axes[0].scatter(rates[key],y+dy,color=color,marker=marker,label=text,s=53)
    axes[0].set(xlim=(-.05,1.05),yticks=y,yticklabels=labels,xlabel="Mean next-token probability")
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    for i,label in enumerate(order):
        mean,lo,hi = interval(odds[label]-odds["Unpatched"])
        axes[1].errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],color=INK,fmt="o",capsize=4)
    axes[1].axvline(0,ls="--",lw=1,color="0.5")
    axes[1].set_xlabel("Change in log odds of a versus x\nMean and 95% paired bootstrap interval")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"Which encoder substitutions shift the next letter?  ·  {len(odds)} fixed prefixes",
                 fontsize=15,weight="bold")
    finish(fig,"presentation_patching.png")


def neighbor_figure(top, card):
    summary = top.groupby("method").expected.agg(["sum","count"]).loc[["Encoder","Characters"]]
    fig,(ax,example) = plt.subplots(1,2,figsize=(10.2,3.7),layout="constrained")
    y = np.arange(2)
    ax.barh(y,summary["sum"]/summary["count"],color=[GREEN,"#8391a1"],height=.52)
    for i,(_,r) in enumerate(summary.iterrows()):
        ax.text(r["sum"]/r["count"]+.006,i,f'{r["sum"]}/{r["count"]}',va="center")
    ax.set(yticks=y,yticklabels=["Encoder cosine","Character n-grams"],xlim=(0,.26),
           xlabel="Closest training target equivalent to expected answer")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["right","top"]].set_visible(False)
    example.axis("off")
    example.text(0,.95,f"One failed operand swap  ·  row {card['row']}",weight="bold",fontsize=13)
    lines = [("Expected",card["new_trg"]),("Model prediction",card["new_pred"]),
             ("Encoder neighbor target",card["neighbors"]["Encoder"][0]["trg"]),
             ("Character neighbor target",card["neighbors"]["Characters"][0]["trg"])]
    for i,(label,value) in enumerate(lines):
        example.text(0,.75-i*.19,label,fontsize=10,color=INK)
        example.text(.58,.75-i*.19,value,fontfamily="monospace",fontsize=11)
    fig.suptitle("Can a nearby training example recover the expected answer?",fontsize=15,weight="bold")
    finish(fig,"presentation_neighbors.png")
