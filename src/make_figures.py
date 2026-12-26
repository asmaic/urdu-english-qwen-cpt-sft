# Turns the raw evaluation outputs into results/summary.json (read by the dashboard and the report)
# and the report figures in report/figures/.
#
# Inputs (downloaded from the Kaggle run into results/):
#   ppl.json, judge.jsonl, generations/*.jsonl, train_log_<run>.json
#   data/cpt/cpt_clean_stats.json, data/sft/sft_stats.json (copied to results/ so the repo has them)
# run: python src/make_figures.py
import glob
import json
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import palette as P
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
from langid import detect

R = "results"
FIG = "report/figures"
SHARES = [("base", 0), ("cpt-50", 50), ("cpt-75", 75), ("cpt-100", 100)]
TASKS = ["qa", "summarization", "translation"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": P.LINE, "axes.labelcolor": P.MUTED,
    "xtick.color": P.MUTED, "ytick.color": P.MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": P.LINE, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": P.INK, "axes.titlelocation": "left",
    "figure.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def curves(log):
    out = defaultdict(list)
    for h in log["log_history"]:
        step = h.get("step")
        for k in ("loss", "eval_loss", "eval_urdu_loss", "eval_english_loss"):
            if k in h and step is not None:
                out[k].append([step, round(h[k], 4)])
        if "tokens_per_sec" in h:
            out["tokens_per_sec"].append(h["tokens_per_sec"])
    return dict(out)


def judge_stats(folder):
    judged = load_jsonl(f"{folder}/judge.jsonl")
    # language check recomputed with the current detector (it also tells Arabic apart from Urdu)
    responses = {(g["model"], g["id"]): g["response"] for f in glob.glob(f"{folder}/generations/*.jsonl") for g in load_jsonl(f)}
    judged = [j for j in judged if (j["model"], j["id"]) in responses]
    for j in judged:
        j["response_lang"] = detect(responses[(j["model"], j["id"])])
        j["lang_ok"] = j["response_lang"] == j["target"]
        # an answer that used (almost) all 384 new tokens never produced <|im_end|>: it did not stop on its own
        j["stopped"] = len(TOK(responses[(j["model"], j["id"])]).input_ids) < 375
    by_model = defaultdict(list)
    for j in judged:
        by_model[j["model"]].append(j)
    out = {}
    for m, rows in by_model.items():
        ok = [r for r in rows if "overall" in r]
        out[m] = {
            "n": len(rows),
            **{k: mean(r[k] for r in ok) for k in ("overall", "correctness", "fluency", "instruction")},
            "lang_match": round(sum(r["lang_ok"] for r in rows) / len(rows), 3),
            "stopped": round(sum(r["stopped"] for r in rows) / len(rows), 3),
            "by_task": {t: mean(r["overall"] for r in ok if r["task"] == t) for t in TASKS},
            "by_target": {l: mean(r["overall"] for r in ok if r["target"] == l) for l in ("ur", "en")},
            "lang_match_by_target": {l: round(mean(r["lang_ok"] for r in rows if r["target"] == l), 3) for l in ("ur", "en")},
            "answer_langs": {k: sum(r["response_lang"] == k for r in rows) for k in ("ur", "en", "ar", "-")},
        }
    return out, sum("overall" not in j for j in judged)


def summarize():
    s = {"ppl": json.load(open(f"{R}/ppl.json"))}
    s["q1"] = [{"model": m, "urdu_share": share, **s["ppl"][m]} for m, share in SHARES if m in s["ppl"]]

    s["judge"], s["judge_unparsed"] = judge_stats(R)
    if os.path.isdir(f"{R}/session1"):  # first SFT runs, before the <|im_end|> fix (kept for the failure analysis)
        s1, _ = judge_stats(f"{R}/session1")
        s["session1"] = {m: s1[m] for m in ("sft-direct", "sft-cpt75") if m in s1}
    s["loss"] = {os.path.basename(f)[10:-5]: {**curves(json.load(open(f))), "minutes": json.load(open(f))["minutes"]}
                 for f in sorted(glob.glob(f"{R}/train_log_*.json"))}
    s["data"] = {"cpt": json.load(open(f"{R}/cpt_clean_stats.json")), "sft": json.load(open(f"{R}/sft_stats.json"))}
    with open(f"{R}/summary.json", "w") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
    return s


def label_points(ax, xs, ys, fmt):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=P.INK)


def fig_q1(s):
    base = next(r for r in s["q1"] if r["urdu_share"] == 0)
    q = [r for r in s["q1"] if r["urdu_share"] > 0]
    xs = [r["urdu_share"] for r in q]
    panels = [("ppl_urdu", "Urdu perplexity  ↓", "{:.1f}"),
              ("ppl_english", "English perplexity  ↓", "{:.1f}"),
              ("arc_easy_acc_norm", "English ARC-Easy accuracy  ↑", "{:.1%}")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 1.75))
    for ax, (k, title, fmt) in zip(axes, panels):
        ys = [r[k] for r in q]
        ax.axhline(base[k], color=P.BASE, lw=1.2, ls="--", zorder=0)
        ax.annotate(f"base\n{fmt.format(base[k])}", (22, base[k]), xytext=(0, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color=P.MUTED, linespacing=1.1,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        ax.plot(xs, ys, color=P.MUTED, lw=1.2, zorder=1)
        ax.scatter(xs, ys, c=[P.SHARE[x] for x in xs], s=46, zorder=2, edgecolors="white", linewidths=1.5)
        label_points(ax, xs, ys, fmt)
        ax.set_title(title)
        ax.set_xticks(xs, [f"{x}%" for x in xs])
        ax.set_xlim(20, 112)
        ax.set_xlabel("Urdu share of the CPT mix")
        allv = ys + [base[k]]
        lo, hi = min(allv), max(allv)
        ax.set_ylim(lo - (hi - lo) * 0.15 - 1e-9, hi + (hi - lo) * 0.3 + 1e-9)
        if k == "arc_easy_acc_norm":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIG}/q1_tradeoff.png")


def fig_cpt_loss(s):
    # training loss is measured on each run's own mix, so only its shape is comparable across runs, not its level
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 1.75), sharey=False)
    for ax, (k, title) in zip(axes, [("loss", "Training loss (own mix)"), ("eval_urdu_loss", "Urdu validation loss"),
                                     ("eval_english_loss", "English validation loss")]):
        for run, share in (("cpt-50", 50), ("cpt-75", 75), ("cpt-100", 100)):
            if run in s["loss"] and k in s["loss"][run]:
                pts = s["loss"][run][k]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=P.SHARE[share], lw=1.2 if k == "loss" else 2,
                        label=f"{share}% Urdu")
                ax.annotate(f"{share}%", (pts[-1][0], pts[-1][1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=7.5, color=P.INK, va="center")
        ax.set_title(title)
        ax.set_xlabel("optimizer step (32k tokens)")
    axes[0].set_ylabel("cross-entropy loss")
    axes[1].legend(loc="upper right", fontsize=7.5)  # the validation curves leave this corner empty
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIG}/cpt_loss.png")


def fig_sft_loss(s):
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    for run, (label, color) in (("sft-direct", P.MODELS["sft-direct"]), ("sft-cpt75", P.MODELS["sft-cpt75"])):
        if run not in s["loss"]:
            continue
        tr, ev = s["loss"][run].get("loss", []), s["loss"][run].get("eval_loss", [])
        ax.plot([p[0] for p in tr], [p[1] for p in tr], color=color, lw=1, alpha=0.35)
        ax.plot([p[0] for p in ev], [p[1] for p in ev], color=color, lw=2, label=f"{label} (val)")
    ax.set_title("SFT loss: train (faint) and validation")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("loss on assistant tokens")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/sft_loss.png")


def fig_judge(s):
    models = [m for m in P.MODELS if m in s["judge"]]
    groups = TASKS + ["overall"]
    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        label, color = P.MODELS[m]
        ys = [s["judge"][m]["by_task"][t] for t in TASKS] + [s["judge"][m]["overall"]]
        xs = [g + (i - (len(models) - 1) / 2) * w for g in range(len(groups))]
        if m in P.HATCHED:
            ax.bar(xs, ys, width=w - 0.03, color="white", label=label, edgecolor=color, linewidth=1, hatch="////")
        else:
            ax.bar(xs, ys, width=w - 0.03, color=color, label=label, edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.05, f"{y:.2f}", ha="center", va="bottom", fontsize=7, color=P.INK)
    ax.set_xticks(range(len(groups)), ["Question answering", "Summarization", "Translation", "All 60 prompts"])
    ax.set_ylim(1, 5.4)
    ax.set_ylabel("judge score (1-5)")
    ax.set_title("LLM-as-a-Judge score by task (mean of correctness, fluency, instruction following)")
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", borderaxespad=0.2)  # bars stay below 3.5, so the top of the plot is free
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/judge_by_task.png")


def paired_bootstrap(a, b, target=None, n=10000, seed=0):
    """Mean judge-score difference a - b over the same prompts, with a 95% CI from resampling prompts (paired bootstrap)."""
    import random
    score = defaultdict(dict)
    for j in load_jsonl(f"{R}/judge.jsonl"):
        if "overall" in j and (target is None or j["target"] == target):
            score[j["model"]][j["id"]] = j["overall"]
    d = [score[a][i] - score[b][i] for i in sorted(score[a]) if i in score[b]]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return {"diff": round(sum(d) / len(d), 3), "ci95": [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)],
            "wins": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d), "losses": sum(x < 0 for x in d), "n": len(d)}


def human_check():
    """Agreement between the LLM judge and our own blind scores on a random sample (filled in by hand)."""
    path = f"{R}/human_check.csv"
    if not os.path.exists(path):
        return None
    import csv
    judge = {(j["model"], j["id"]): j["overall"] for j in load_jsonl(f"{R}/judge.jsonl") if "overall" in j}
    key = json.load(open(f"{R}/human_check_key.json"))
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r.get("human_score_1_to_5", "").strip()]
    if not rows:
        return None
    pairs = [(judge[tuple(key[r["row"]])], float(r["human_score_1_to_5"])) for r in rows]
    within1 = sum(abs(a - b) <= 1 for a, b in pairs) / len(pairs)
    rank = lambda v: [sorted(v).index(x) + (sorted(v).count(x) - 1) / 2 for x in v]
    a, b = rank([p[0] for p in pairs]), rank([p[1] for p in pairs])
    rho = statistics.correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None
    return {"n": len(pairs), "within_1": round(within1, 3), "spearman": round(rho, 3) if rho is not None else None,
            "mean_judge": round(statistics.mean(p[0] for p in pairs), 2),
            "mean_human": round(statistics.mean(p[1] for p in pairs), 2)}


def make_human_sheet(n=30, seed=1):
    """Writes results/human_check.csv: a random sample of answers to score by hand, blind. The sheet shows neither the
    judge's score nor the model; results/human_check_key.json maps each row number back to (model, prompt id)."""
    import csv
    import random
    path = f"{R}/human_check.csv"
    if os.path.exists(path):
        return
    judged = sorted((j["model"], j["id"]) for j in load_jsonl(f"{R}/judge.jsonl") if "overall" in j)
    gens = {(g["model"], g["id"]): g for f in glob.glob(f"{R}/generations/*.jsonl") for g in load_jsonl(f)}
    keys = random.Random(seed).sample(judged, n)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "task", "prompt", "reference", "response", "human_score_1_to_5", "notes"])
        for i, k in enumerate(keys, 1):
            g = gens[k]
            w.writerow([i, g["task"], g["prompt"], g["reference"], g["response"], "", ""])
    json.dump({str(i): k for i, k in enumerate(keys, 1)}, open(f"{R}/human_check_key.json", "w"), indent=1)


def main():
    os.makedirs(FIG, exist_ok=True)
    s = summarize()
    make_human_sheet()
    s["human_check"] = human_check()
    s["ci"] = {"ours_vs_instruct": paired_bootstrap("sft-cpt75", "instruct-own-prompt"),
               "ours_vs_instruct_urdu_answer": paired_bootstrap("sft-cpt75", "instruct-own-prompt", "ur"),
               "ours_vs_instruct_english_answer": paired_bootstrap("sft-cpt75", "instruct-own-prompt", "en"),
               "ours_vs_direct_sft": paired_bootstrap("sft-cpt75", "sft-direct")}
    with open(f"{R}/summary.json", "w") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
    fig_q1(s)
    fig_cpt_loss(s)
    fig_sft_loss(s)
    fig_judge(s)
    print(json.dumps({k: s[k] for k in ("ppl", "judge", "human_check")}, indent=1))


if __name__ == "__main__":
    main()
