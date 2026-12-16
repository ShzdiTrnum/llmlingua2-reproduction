"""Paper vs. this reproduction (Mistral-7B-v0.1 target LLM, LLMLingua-2 Table 4 setting).
Reproduction numbers are read from results/*.json; paper numbers are from Pan et al. (2024), Table 4."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load(p): return json.load(open(os.path.join(ROOT, p)))

ours = {
    "MeetingBank QA\n(accuracy)": (load("results/meetingbank/qa_origin_metrics.json")["qa_score"],
                                   load("results/meetingbank/qa_llmlingua2_r33_metrics.json")["qa_score"]),
    "MeetingBank summary\n(ROUGE-1)": (100 * load("results/meetingbank/summ_origin_metrics.json")["rouge1"],
                                       100 * load("results/meetingbank/summ_llmlingua2_r33_metrics.json")["rouge1"]),
    "LongBench single-doc\n(F1, avg of 4 tasks)": (load("results/longbench/origin_metrics.json")["avg"],
                                                    load("results/longbench/llmlingua2_target2000_metrics.json")["avg"]),
}
paper = {  # (original prompt, LLMLingua-2)
    "MeetingBank QA\n(accuracy)": (66.95, 76.22),
    "MeetingBank summary\n(ROUGE-1)": (26.26, 30.18),
    "LongBench single-doc\n(F1, avg of 4 tasks)": (24.5, 26.8),
}

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_PAPER, C_OURS = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
conds = ["Original prompt", "LLMLingua-2"]
w = 0.36
for ax, (name, (o_orig, o_comp)) in zip(axes, ours.items()):
    p_orig, p_comp = paper[name]
    xs = [0, 1]
    for dx, vals, col, lab in [(-w/2 - 0.01, (p_orig, p_comp), C_PAPER, "Paper (Table 4)"),
                               (w/2 + 0.01, (o_orig, o_comp), C_OURS, "This reproduction")]:
        bars = ax.bar([x + dx for x in xs], vals, width=w, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
    ax.set_xticks(xs); ax.set_xticklabels(conds)
    ax.set_title(name, fontsize=10.5, color=TEXT, pad=8)
    ax.set_ylim(0, max(p_orig, p_comp, o_orig, o_comp) * 1.18)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=0)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.text(0.5, -0.02, "Target LLM: Mistral-7B-v0.1 (vLLM, 8k context). Reproduction context limits differ from the paper; see README.",
         ha="center", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.02, 1, 0.92))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
out = os.path.join(ROOT, "figures", "results_vs_paper.png")
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("saved ->", out)
