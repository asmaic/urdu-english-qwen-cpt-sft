# Live demo + results dashboard for the bilingual Urdu-English Qwen2.5-0.5B assistant.
# run: python app/app.py    (then open http://127.0.0.1:7860)
#
# Models are looked up in models/<name> first (downloaded from the Kaggle run), then on the Hugging Face Hub.
import html
import json
import os
import sys
import threading
from functools import lru_cache

import gradio as gr
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import palette as P  # noqa: E402
from chat_format import CHATML, SYSTEM  # noqa: E402
from langid import NAMES, detect  # noqa: E402

HUB_USER = os.environ.get("HF_USER", "asmaimran")
MODELS = {  # label -> (local folder, hub id)
    "CPT → SFT (ours)": ("models/sft-cpt75", f"{HUB_USER}/qwen2.5-0.5b-urdu-english-cpt-sft"),
    "Direct SFT (no CPT)": ("models/sft-direct", f"{HUB_USER}/qwen2.5-0.5b-urdu-english-direct-sft"),
    "Qwen2.5-0.5B-Instruct (official)": (None, "Qwen/Qwen2.5-0.5B-Instruct"),
}
QWEN_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # Instruct's own default prompt
OURS = "CPT → SFT (ours)"
COLOR = {OURS: P.URDU, "Direct SFT (no CPT)": P.ROSE, "Qwen2.5-0.5B-Instruct (official)": P.INSTRUCT}
ABOUT = {OURS: "read 12M tokens of Urdu first (CPT), then learned to chat (SFT)",
         "Direct SFT (no CPT)": "learned to chat on the same data, with no extra Urdu reading",
         "Qwen2.5-0.5B-Instruct (official)": "Alibaba's own chat model, for comparison"}
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

EXAMPLES = [
    "پاکستان کے تین بڑے شہروں کے نام بتائیں اور ہر ایک کی ایک خاص بات لکھیں۔",
    "Explain what a black hole is to a 10-year-old.",
    "Translate into Urdu: Education is the key to a better future.",
    "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں: آج موسم بہت خوشگوار ہے۔",
    "صحت مند رہنے کے لیے پانچ عادتیں بتائیں۔",
    "Write a short polite email asking my teacher for a deadline extension.",
]


# ---------- models ----------
@lru_cache(maxsize=2)  # two 0.5B models fit comfortably on an 8 GB laptop
def load(label):
    local, hub = MODELS[label]
    path = os.path.join(ROOT, local) if local and os.path.isdir(os.path.join(ROOT, local)) else hub
    tok = AutoTokenizer.from_pretrained(path)
    tok.chat_template = CHATML
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(DEVICE).eval()
    return tok, model


def language(text):
    return NAMES[detect(text)]


def stream(label, messages, temperature, max_tokens):
    tok, model = load(label)
    system = QWEN_SYSTEM if MODELS[label][0] is None else SYSTEM
    text = tok.apply_chat_template([{"role": "system", "content": system}] + messages, tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**enc, streamer=streamer, max_new_tokens=int(max_tokens), repetition_penalty=1.1,
              eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")],
              pad_token_id=tok.convert_tokens_to_ids("<|endoftext|>"))
    kw.update(do_sample=True, temperature=float(temperature), top_p=0.9) if temperature > 0 else kw.update(do_sample=False)
    threading.Thread(target=model.generate, kwargs=kw, daemon=True).start()
    out = ""
    for piece in streamer:
        out += piece
        yield out


def badge(text):
    lang = language(text)
    if not lang:
        return ""
    return f'<span class="lang-badge {lang.lower()}">answered in {lang}</span>'


# ---------- chat tab ----------
def chat(message, history, label, temperature, max_tokens):
    history = (history or []) + [{"role": "user", "content": message}]
    msgs = [{"role": m["role"], "content": m["content"]} for m in history if isinstance(m.get("content"), str)]
    history.append({"role": "assistant", "content": ""})
    for partial in stream(label, msgs, temperature, max_tokens):
        history[-1]["content"] = partial
        yield history, "", badge(partial)


def compare(prompt, temperature, max_tokens):
    outs = ["", "", ""]
    badges = ["", "", ""]
    for i, label in enumerate(MODELS):
        for partial in stream(label, [{"role": "user", "content": prompt}], temperature, max_tokens):
            outs[i] = partial
            badges[i] = badge(partial)
            yield *outs, *badges


# ---------- results dashboard ----------
def summary():
    path = os.path.join(ROOT, "results/summary.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def style(fig, height=320):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=50, r=20, t=50, b=40),
                      font=dict(family="Inter, sans-serif", size=13, color=P.INK),
                      hoverlabel=dict(font_size=13, bgcolor=P.INK, font_color="#FAF8F0", bordercolor=P.INK),
                      legend=dict(orientation="h", y=-0.22, x=0, entrywidthmode="fraction", entrywidth=0.33),
                      plot_bgcolor=P.SURFACE, paper_bgcolor=P.SURFACE)
    fig.update_xaxes(showgrid=False, linecolor=P.LINE, tickfont=dict(color=P.MUTED))
    fig.update_yaxes(gridcolor=P.LINE, linecolor=P.LINE, tickfont=dict(color=P.MUTED), zeroline=False)
    return fig


def fig_q1(s):
    base = next(r for r in s["q1"] if r["urdu_share"] == 0)
    q = [r for r in s["q1"] if r["urdu_share"] > 0]
    xs = [f'{r["urdu_share"]}% Urdu' for r in q]
    cols = [P.SHARE[r["urdu_share"]] for r in q]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=(
        "Urdu perplexity ↓", "English perplexity ↓", "English ARC-Easy accuracy ↑"))
    for c, (k, fmt) in enumerate([("ppl_urdu", ".1f"), ("ppl_english", ".1f"), ("arc_easy_acc_norm", ".1%")], 1):
        ys = [r[k] for r in q]
        fig.add_hline(y=base[k], line=dict(color=P.BASE, width=1.5, dash="dash"), row=1, col=c)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers+text", line=dict(color=P.MUTED, width=1.5),
                                 marker=dict(size=14, color=cols, line=dict(color=P.SURFACE, width=2)),
                                 text=[format(y, fmt) for y in ys], textposition="top center", cliponaxis=False,
                                 hovertemplate="%{x}<br>%{y:" + fmt + "}<extra></extra>", showlegend=False), 1, c)
    fig.update_annotations(font=dict(size=13, color=P.INK), selector=dict(yref="paper"))
    fig.update_yaxes(tickformat=".0%", row=1, col=3)
    for c, k in enumerate(("ppl_urdu", "ppl_english", "arc_easy_acc_norm"), 1):
        v = [r[k] for r in q] + [base[k]]
        pad = (max(v) - min(v)) * 0.25
        fig.update_yaxes(range=[min(v) - pad, max(v) + pad], row=1, col=c)
    style(fig, 320)
    fig.update_layout(margin=dict(t=70))
    return fig


def bug_panel(s):
    """The first SFT runs never stopped talking; this card shows what was wrong and what the fix changed."""
    if "session1" not in s or "sft-cpt75" not in s["judge"]:
        return ""
    before, after = s["session1"]["sft-cpt75"], s["judge"]["sft-cpt75"]
    stat = lambda v, l, w: (f'<div class="bug-stat"><div class="v">{v}</div><div class="l">{l}</div>'
                            f'<div class="meter"><i style="--w:{w:.0%}"></i></div></div>')
    return f"""<div class="bug rise">
      <div class="bug-text"><div class="eyebrow">Failure we found and fixed</div>
        <h4>The model that never stopped talking</h4>
        <p>A chat model ends its turn by writing a special token, <code>&lt;|im_end|&gt;</code>. In the base Qwen model that
        token was never trained: its vector is a near-copy of about 3,000 unused or rare tokens, so it was almost never picked, and our
        first fine-tuned models rambled on until the length limit. LoRA cannot fix that, so we also trained those two rows of
        the embedding table and retrained.</p></div>
      <div class="bug-col"><div class="cap">First run</div>
        {stat(f"{before['stopped']:.0%}", "answers that ended on their own", before['stopped'])}
        {stat(f"{before['overall']:.2f}", "judge score / 5", before['overall'] / 5)}</div>
      <div class="bug-col fixed"><div class="cap">After the fix</div>
        {stat(f"{after['stopped']:.0%}", "answers that ended on their own", after['stopped'])}
        {stat(f"{after['overall']:.2f}", "judge score / 5", after['overall'] / 5)}</div>
    </div>"""


def fig_judge(s):
    tasks = [("qa", "Question answering"), ("summarization", "Summarization"), ("translation", "Translation")]
    fig = go.Figure()
    for m, (label, color) in P.MODELS.items():
        if m not in s["judge"]:
            continue
        j = s["judge"][m]
        ys = [j["by_task"][t] for t, _ in tasks] + [j["overall"]]
        marker = (dict(color=P.SURFACE, line=dict(color=color, width=1.5), pattern=dict(shape="/", fgcolor=color, size=6))
                  if m in P.HATCHED else dict(color=color))
        fig.add_trace(go.Bar(name=label, x=[n for _, n in tasks] + ["All 60 prompts"], y=ys, marker=marker,
                             text=[f"{y:.2f}" for y in ys], textposition="outside", textfont=dict(color=P.INK),
                             hovertemplate=label + "<br>%{x}: %{y:.2f} / 5<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, barcornerradius=4,
                      yaxis=dict(range=[1, 5.3], title="judge score (1–5)"))
    return style(fig, 360)


def fig_loss(s):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07, subplot_titles=(
        "Training loss (each run on its own mix)", "Urdu validation loss ↓", "English validation loss ↓"))
    for run, share in (("cpt-50", 50), ("cpt-75", 75), ("cpt-100", 100)):
        L = s["loss"].get(run, {})
        for c, k in enumerate(("loss", "eval_urdu_loss", "eval_english_loss"), 1):
            pts = L.get(k, [])
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                     line=dict(color=P.SHARE[share], width=1.5 if k == "loss" else 2.5), name=f"{share}% Urdu",
                                     legendgroup=run, showlegend=c == 1,
                                     hovertemplate=f"{share}% Urdu<br>step %{{x}}<br>loss %{{y:.3f}}<extra></extra>"), 1, c)
    fig.update_xaxes(title="training step")
    style(fig, 350)
    fig.update_layout(legend=dict(orientation="h", y=-0.36, x=0.5, xanchor="center", entrywidthmode="pixels", entrywidth=110),
                      margin=dict(t=60, b=95))
    return fig


ANSWERS = {
    "q1": '<div class="answer rise"><span class="pill">Answer</span>more Urdu always lowers Urdu perplexity (6.2 → 5.8 → 5.5), but English only suffers when no '
          'English is replayed: at 100% Urdu, English perplexity rises 11% and ARC-Easy falls 4 points. A 25% English replay keeps English '
          'where it was, so our final model uses 75% Urdu.</div>',
    "q2": '<div class="answer rise"><span class="pill">Answer</span>for Urdu, yes: after the same SFT, the CPT-first model reads Urdu text much better '
          '(perplexity 6.5 vs 8.4) and scores higher on tasks that need an Urdu answer and on translation (judge chart above). But on 60 prompts the overall '
          'judge difference (2.69 vs 2.61) is within noise, and English is the same.</div>',
}


MIX_SAY = {
    50: "Half Urdu, half English. Urdu gets much easier for the model and English holds steady, "
        "but Urdu improves less than with a bigger Urdu share.",
    75: "Our pick. Nearly all of the Urdu gain, and English stays where it was: the 25% English "
        "replay reminds the model of what it already knew.",
    100: "Only Urdu. Urdu is easiest here, but with nothing to remind it of English, English perplexity "
         "rises and the English quiz score falls back to where the base model was.",
}


def mix_html(s, choice):
    """Q1 explorer: pick an Urdu share, see what it did to Urdu and English compared with the untouched base model."""
    share = int(choice.split("%")[0])
    r = next(x for x in s["q1"] if x["urdu_share"] == share)
    base = next(x for x in s["q1"] if x["urdu_share"] == 0)
    cards = ""
    for k, name, higher_better in (("ppl_urdu", "Urdu perplexity ↓", False), ("ppl_english", "English perplexity ↓", False),
                                   ("arc_easy_acc_norm", "English quiz (ARC-Easy) ↑", True)):
        v, b = r[k], base[k]
        if higher_better:
            change, shown, base_shown = (v - b) * 100, f"{v:.1%}", f"{b:.1%}"
            delta = f"{change:+.1f} points"
            better = change > 1
            worse = change < -1
        else:
            change, shown, base_shown = (v - b) / b, f"{v:.2f}", f"{b:.2f}"
            delta = f"{change:+.0%}"
            better, worse = change < -0.02, change > 0.02
        tone, word = ("good", "better") if better else ("bad", "worse") if worse else ("same", "about the same")
        cards += (f'<div class="mix-card"><div class="t">{name}</div><div class="n">{shown}</div>'
                  f'<span class="d {tone}">{delta} · {word}</span><div class="base">base model: {base_shown}</div></div>')
    eng = 100 - share
    bar = f'<div class="u" style="width:{share}%">{share}% Urdu</div>' + (
        f'<div class="e" style="width:{eng}%">{eng}% English</div>' if eng else "")
    return (f'<div class="mix rise"><div class="mix-bar">{bar}</div><div class="mix-cards stagger">{cards}</div>'
            f'<div class="mix-say">{MIX_SAY[share]}</div></div>')


def kpis(s):
    if not s:
        return '<div class="empty">Results appear here after the evaluation run (results/summary.json).</div>'
    ppl, j = s["ppl"], s["judge"]
    ours, inst = j.get("sft-cpt75", {}), j.get("instruct-own-prompt", j.get("instruct", {}))
    drop = 1 - ppl["cpt-75"]["ppl_urdu"] / ppl["base"]["ppl_urdu"]
    ur_share = s["data"]["sft"]["train/lang=ur"] / s["data"]["sft"]["train/conversations"]
    meter = lambda w, ghost=False: f'<div class="meter{" ghost" if ghost else ""}"><i style="--w:{w:.1%}"></i></div>'
    tiles = [  # value, label, bars, footnote
        (f'{ppl["base"]["ppl_urdu"]:.1f} → {ppl["cpt-75"]["ppl_urdu"]:.1f}', "Urdu perplexity, base → after CPT",
         meter(drop), f"{drop:.0%} lower: the model reads Urdu with much less surprise"),
        (f'{ours.get("overall", 0):.2f} / 5', "AI-judge score of our assistant",
         meter(ours.get("overall", 0) / 5) + meter(inst.get("overall", 0) / 5, True),
         f'grey bar: Qwen-Instruct at its best, {inst.get("overall", 0):.2f} / 5'),
        (f'{ours.get("lang_match", 0):.0%}', "answers in the right language",
         meter(ours.get("lang_match", 0)) + meter(inst.get("lang_match", 0), True),
         f'grey bar: Qwen-Instruct at its best, {inst.get("lang_match", 0):.0%}'),
        (f'{s["data"]["sft"]["train/conversations"]:,}', "chat examples used for SFT",
         meter(ur_share), f"{ur_share:.0%} of them in Urdu"),
    ]
    return '<div class="kpis stagger">' + "".join(
        f'<div class="kpi k{i}"><div class="v">{v}</div><div class="l">{l}</div>{bars}<div class="h">{h}</div></div>'
        for i, (v, l, bars, h) in enumerate(tiles, 1)) + "</div>"


def table(s):
    rows = ""
    for m, (label, color) in P.MODELS.items():
        if m not in s["judge"]:
            continue
        j, p = s["judge"][m], s["ppl"].get("instruct" if m == "instruct-own-prompt" else m, {})
        bg = f"repeating-linear-gradient(45deg,{color} 0 2px,#fff 2px 4px)" if m in P.HATCHED else color
        rows += (f'<tr class="{"ours" if m == "sft-cpt75" else ""}"><td><span class="dot" style="background:{bg};border:1px solid {color}"></span>{label}</td>'
                 f'<td>{p.get("ppl_urdu", float("nan")):.1f}</td><td>{p.get("ppl_english", float("nan")):.1f}</td>'
                 f'<td>{j["correctness"]:.2f}</td><td>{j["fluency"]:.2f}</td><td>{j["instruction"]:.2f}</td>'
                 f'<td><b>{j["overall"]:.2f}</b></td><td>{j["lang_match"]:.0%}</td><td>{j["stopped"]:.0%}</td></tr>')
    return ('<table class="res"><thead><tr><th>Model</th><th>Urdu PPL ↓</th><th>English PPL ↓</th><th>Correct</th>'
            '<th>Fluent</th><th>Follows instr.</th><th>Judge overall</th><th>Right language</th><th>Stops on its own</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>"
            '<p class="note">"Right language" is read from the script\'s letters, so an answer in Persian counts as Urdu; '
            "this flatters Qwen-Instruct, which sometimes answers in Persian.</p>")


def examples_index():
    gens = {}
    d = os.path.join(ROOT, "results/generations")
    if not os.path.isdir(d):
        return {}, []
    for f in os.listdir(d):
        for l in open(os.path.join(d, f), encoding="utf-8"):
            g = json.loads(l)
            gens.setdefault(g["id"], {"prompt": g["prompt"], "reference": g["reference"], "task": g["task"]})[g["model"]] = g["response"]
    judge = {}
    jp = os.path.join(ROOT, "results/judge.jsonl")
    if os.path.exists(jp):
        for l in open(jp, encoding="utf-8"):
            j = json.loads(l)
            judge[(j["model"], j["id"])] = j
    return {"gens": gens, "judge": judge}, sorted(gens)


EX, EX_IDS = examples_index()


def show_example(pid):
    if not pid:
        return ""
    g = EX["gens"][pid]
    out = (f'<div class="ex-prompt rise"><div class="cap">Prompt · {g["task"]}</div><div class="bidi">{g["prompt"]}</div></div>'
            f'<div class="ex-ref"><div class="cap">Reference answer</div><div class="bidi">{g["reference"]}</div></div><div class="ex-grid stagger">')
    for m, (label, color) in P.MODELS.items():
        if m not in g:
            continue
        j = EX["judge"].get((m, pid), {})
        score = f'{j["overall"]:.1f} / 5' if "overall" in j else "n/a"
        tone = "hi" if j.get("overall", 0) >= 4 else "lo" if 0 < j.get("overall", 0) <= 2 else ""
        why = j.get("reason", "")
        out += (f'<div class="ex-card" style="border-top:3px {"dashed" if m in P.HATCHED else "solid"} {color}"><div class="cap">{label}'
                 f'<span class="score {tone}">{score}</span></div><div class="bidi">{g[m] or "<i>(empty)</i>"}</div>'
                 f'<div class="why">{why}</div></div>')
    return out + "</div>"


# ---------- explainer ----------
def svg(name):
    return open(os.path.join(ROOT, "docs", name), encoding="utf-8").read()


GLOSSARY = [
    ("Language model", "A program that has read a lot of text and learned to guess the next word. Chatbots are language models that were then taught to answer questions."),
    ("Qwen2.5-0.5B", "The small open model we started from: 0.5 billion numbers (parameters). Small enough to run on a laptop, but weak in Urdu out of the box."),
    ("Token", "The piece of text a model reads at a time. Qwen splits an average Urdu word into about 3.1 tokens and an English word into about 1.4, so the same sentence costs it more than twice as much work in Urdu."),
    ("CPT · continual pre-training", "Stage 2. We keep the model's original training going, but on Urdu text, so it gets better at reading and writing Urdu."),
    ("Catastrophic forgetting", "If the model only reads Urdu, it can lose some English. Mixing 25% English text back in (a “replay buffer”) protects it."),
    ("SFT · supervised fine-tuning", "Stage 3. We show the model thousands of example conversations so it learns to follow instructions and reply in the user's language."),
    ("LoRA", "Instead of changing all 0.5 billion numbers, we train small add-on matrices (about 7% of the size). Much cheaper, and it fits on a free GPU."),
    ("ChatML", "A fixed format that marks who is speaking: <|im_start|>user … <|im_end|>. The model ends its answer by writing <|im_end|>, so it has to learn that token too (see the bug on the Results tab)."),
    ("Perplexity (PPL)", "How “surprised” the model is by real text. Lower is better. A perplexity of 10 means the model is, on average, choosing between about 10 likely next tokens."),
    ("LLM-as-a-Judge", "A much larger AI model (Qwen3-14B) grades each answer from 1 to 5 against a reference answer, so we can compare models on 60 prompts without grading by hand."),
]


def diagram_html():
    return f'<div class="diagram rise">{svg("pipeline.svg")}</div>'


def glossary_html():
    tints = ("#D7D9B1", "#E6CDD5", "#C9DAEA", "#E4DFC2")
    cards = "".join(f'<details class="g-card"{" open" if i < 2 else ""}><summary><span class="ix" style="--c:{tints[i % 4]}">{i + 1}</span>{t}</summary>'
                    f'<div class="g-def">{d}</div></details>' for i, (t, d) in enumerate(GLOSSARY))
    return f'<div class="g-grid stagger">{cards}</div>'


@lru_cache(maxsize=1)
def qwen_tokenizer():  # our models keep Qwen's tokenizer unchanged
    local = os.path.join(ROOT, MODELS[OURS][0])
    return AutoTokenizer.from_pretrained(local if os.path.isdir(local) else "Qwen/Qwen2.5-0.5B")


def tok_card(text, cls, name):
    text = (text or "").strip()
    if not text:
        return f'<div class="tok {cls}"><div class="cap">{name}</div><div class="note">Type something to see how Qwen splits it.</div></div>', 0, 0
    enc = qwen_tokenizer()(text, return_offsets_mapping=True, add_special_tokens=False)
    chips, last = [], None
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if (a, b) == last:  # several tokens for one character (rare symbols): show the character once
            continue
        last, piece = (a, b), text[a:b]
        shown = html.escape(piece) if piece.strip() else "␣"
        chips.append(f'<span class="tok-chip c{len(chips) % 4}{" sp" if not piece.strip() else ""}" '
                     f'style="animation-delay:{min(len(chips), 40) * 14}ms">{shown}</span>')
    n, words = len(enc["input_ids"]), max(1, len(text.split()))
    return (f'<div class="tok {cls}"><div class="cap">{name}</div><div class="tok-head"><div class="n">{n}<small>tokens</small></div>'
            f'<div class="r">{n / words:.1f} tokens per word</div></div><div class="tok-chips">{"".join(chips)}</div></div>'), n, words


def tokens_html(en, ur):
    en_card, n_en, _ = tok_card(en, "en", "English")
    ur_card, n_ur, _ = tok_card(ur, "ur", "Urdu")
    vs = ""
    if n_en and n_ur:
        vs = (f'<div class="tok-vs rise">Same meaning, <b>{n_ur / n_en:.1f}×</b> the tokens in Urdu. The model predicts text one token '
              f'at a time, so every Urdu sentence is more work for it. CPT does not change how text is split; it makes the model '
              f'much better at predicting these Urdu pieces (perplexity 13.4 → 5.8).</div>')
    return f'<div class="g-grid">{en_card}{ur_card}</div>{vs}'


TOKEN_PAIRS = [
    ["Education is the key to a better future.", "تعلیم ایک بہتر مستقبل کی کنجی ہے۔"],
    ["The weather is very pleasant today.", "آج موسم بہت خوشگوار ہے۔"],
    ["Tell me five habits for staying healthy.", "صحت مند رہنے کے لیے پانچ عادتیں بتائیں۔"],
]


# ---------- layout ----------
CSS = open(os.path.join(ROOT, "app", "style.css"), encoding="utf-8").read()
# Always light: Gradio follows the system's dark mode, but the cards, charts and diagram are designed for a light page.
FORCE_LIGHT = ("<script>(() => { const u = new URL(window.location.href);"
               " if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }"
               " })();</script>")
HEAD = (FORCE_LIGHT + '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Arabic:wght@400;500;600&display=swap" rel="stylesheet">')
OLIVE = gr.themes.Color("#F7F6EC", "#F0EEDB", "#E1DBAE", "#CEC383", "#A3922F", "#857418", "#6B5D22", "#574B1A", "#463C15",
                        "#352E10", "#241F0B", name="olive")
THEME = gr.themes.Base(primary_hue=OLIVE, neutral_hue=gr.themes.colors.stone, radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.Font("Noto Sans Arabic"), gr.themes.Font("system-ui"),
                             gr.themes.Font("sans-serif")]).set(
    body_background_fill="#FAF8F0", body_text_color="#5C4A44", body_text_color_subdued="#6E5F59",
    background_fill_primary="#FFFDF8", background_fill_secondary="#FFFFFF",
    block_background_fill="#FFFDF8", block_border_color="#E7E2D3", block_border_width="1px",
    block_shadow="0 1px 2px rgba(64,46,42,.05), 0 6px 20px -12px rgba(64,46,42,.25)",
    block_radius="16px", block_label_text_color="#6E5F59", block_title_text_color="#402E2A",
    block_label_background_fill="#F4F2E6", border_color_primary="#E7E2D3", border_color_accent="#84732B",
    border_color_accent_subdued="#CEC383", color_accent="#6B5D22", color_accent_soft="#EFF0DC",
    button_primary_background_fill="#402E2A", button_primary_background_fill_hover="#6B5D22",
    button_primary_text_color="#FAF8F0", button_primary_border_color="#402E2A",
    button_secondary_background_fill="#FFFDF8", button_secondary_background_fill_hover="#F1F2E2",
    button_secondary_border_color="#E7E2D3", button_secondary_text_color="#402E2A",
    input_background_fill="#FFFFFF", input_border_color="#E7E2D3", input_border_color_focus="#84732B",
    checkbox_background_color_selected="#6B5D22", checkbox_border_color_selected="#6B5D22",
    checkbox_label_background_fill_selected="#F0EEDB", checkbox_label_border_color_selected="#CEC383",
    checkbox_label_text_color_selected="#402E2A",
    slider_color="#84732B", loader_color="#84732B", shadow_drop="0 1px 2px rgba(64,46,42,.06)")


def hero_html():
    peek = ""
    g = EX.get("gens", {}).get("qa-ur-03", {}) if EX else {}
    if g.get("sft-cpt75"):
        j = EX["judge"].get(("sft-cpt75", "qa-ur-03"), {})
        score = f' · judge: <b>{j["overall"]:.0f} / 5</b>' if "overall" in j else ""
        peek = (f'<div class="peek"><div class="cap">A real answer from our model</div>'
                f'<div class="q">{html.escape(g["prompt"])}</div><div class="typing"><i></i><i></i><i></i></div>'
                f'<div class="a">{"".join(f"<div>{html.escape(l)}</div>" for l in g["sft-cpt75"].splitlines() if l.strip())}</div>'
                f'<div class="src">test prompt qa-ur-03, answered with no help{score}</div></div>')
    return f"""<header class="hero"><span class="blob b1"></span><span class="blob b2"></span><span class="blob b3"></span>
        <div class="rise"><div class="eyebrow">CS 417 · Large Language Models · Semester Project</div>
        <h1><span class="u">Urdu</span>–<span class="e">English</span><br>Mini Assistant</h1>
        <p>A small open model (Qwen2.5-0.5B) that first read 12 million tokens of Urdu, then learned to chat in Urdu and English.
        Talk to it, put it next to the official Qwen chat model, and see how each training step changed it.</p>
        <div class="hero-tags"><span class="t1">0.5 billion parameters</span><span class="t2">Urdu + English</span>
        <span class="t3">Runs on a laptop</span></div></div>{peek}</header>"""


def lead(text):
    return gr.HTML(f'<p class="tab-lead rise">{text}</p>')


def build():
    s = summary()
    with gr.Blocks(title="Urdu–English Mini Assistant") as demo:
        gr.HTML(hero_html())
        with gr.Tabs():
            with gr.Tab("Chat"):
                lead("<b>Ask anything in Urdu or English.</b> A good bilingual assistant answers in the language you used.")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        bot = gr.Chatbot(height=470, show_label=False, elem_id="chat", layout="bubble",
                                         placeholder="<div class='ph'><div class='big'><span class='u ur'>سلام</span> · "
                                                     "<span class='e'>Hello</span></div>Pick an example below or type your own.</div>")
                        with gr.Row():
                            box = gr.Textbox(placeholder="Type a message… / اپنا پیغام لکھیں", show_label=False, scale=8,
                                             elem_id="msg", rtl=False, autofocus=True)
                            send = gr.Button("Send", variant="primary", scale=1, min_width=90)
                        gr.Examples(EXAMPLES, inputs=box, label="Try one")
                    with gr.Column(scale=1, min_width=260):
                        model = gr.Radio(list(MODELS), value=OURS, label="Model")
                        gr.HTML('<div class="model-key">' + "".join(
                            f'<div style="--c:{COLOR[m]}"><b>{m}</b>: {ABOUT[m]}</div>' for m in MODELS) + "</div>"
                            '<div class="note">After each answer, a badge shows which language the model replied in.</div>')
                        lang = gr.HTML()
                        with gr.Accordion("Generation settings", open=False):
                            temp = gr.Slider(0, 1.2, value=0.0, step=0.1, label="Temperature (0 = always the same answer)")
                            maxt = gr.Slider(64, 768, value=384, step=32, label="Max new tokens")
                        clear = gr.Button("New conversation", variant="secondary")
                send.click(chat, [box, bot, model, temp, maxt], [bot, box, lang])
                box.submit(chat, [box, bot, model, temp, maxt], [bot, box, lang])
                clear.click(lambda: ([], ""), None, [bot, lang])

            with gr.Tab("Compare models"):
                lead("<b>One prompt, three models, side by side.</b> They answer one after another, so the third takes a moment.")
                with gr.Row():
                    cp = gr.Textbox(placeholder="Prompt in Urdu or English…", show_label=False, scale=8)
                    go_btn = gr.Button("Compare", variant="primary", scale=1, min_width=100)
                gr.Examples(EXAMPLES, inputs=cp, label="Try one")
                outs, badges = [], []
                with gr.Row(equal_height=True):
                    for label in MODELS:
                        with gr.Column(elem_classes="cmp-col"):
                            tag = '<span class="tag">ours</span>' if label == OURS else ""
                            gr.HTML(f'<div class="cmp-title" style="--c:{COLOR[label]}">{label}{tag}</div>')
                            outs.append(gr.Markdown("<span class='wait'>The answer will appear here.</span>", elem_classes="cmp-out bidi"))
                            badges.append(gr.HTML())
                ctemp = gr.State(0.0)
                cmax = gr.State(320)
                go_btn.click(compare, [cp, ctemp, cmax], outs + badges)
                cp.submit(compare, [cp, ctemp, cmax], outs + badges)

            with gr.Tab("Results"):
                gr.HTML(kpis(s))
                if s:
                    gr.HTML('<h3 class="sec">How good are the answers? <span class="sub">A bigger model (Qwen3-14B) graded every answer '
                            'to 60 bilingual test prompts from 1 to 5. Hover the bars for exact scores.</span></h3>')
                    gr.Plot(fig_judge(s), show_label=False)
                    gr.HTML(table(s))
                    gr.HTML(bug_panel(s))
                    gr.HTML('<h3 class="sec"><span class="num">Q1</span>Does more Urdu cost English? <span class="sub">We trained three '
                            'copies on the same 12M tokens and changed only the language mix. Pick one to see what it did.</span></h3>')
                    mix_pick = gr.Radio(["50% Urdu", "75% Urdu", "100% Urdu"], value="75% Urdu", show_label=False, elem_id="mixpick")
                    mix_out = gr.HTML(mix_html(s, "75% Urdu"))
                    mix_pick.change(lambda c: mix_html(s, c), mix_pick, mix_out)
                    gr.HTML('<p class="tab-lead">All three side by side (dashed line = base model before CPT):</p>')
                    gr.Plot(fig_q1(s), show_label=False)
                    gr.Plot(fig_loss(s), show_label=False)
                    gr.HTML(ANSWERS["q1"])
                    gr.HTML('<h3 class="sec"><span class="num">Q2</span>Does reading Urdu first (CPT) help? <span class="sub">Same chat '
                            'training for both, only the starting model differs. Compare the olive and rose bars in the judge chart above.</span></h3>')
                    gr.HTML(ANSWERS["q2"])
                    gr.HTML('<h3 class="sec">Read the answers yourself <span class="sub">Every test prompt, every model, with the judge\'s '
                            'score and reason. Type in the box to search by id (qa, sum, tr; ur or en).</span></h3>')
                    pick = gr.Dropdown(EX_IDS, value=EX_IDS[0] if EX_IDS else None, label="Evaluation prompt", filterable=True)
                    ex = gr.HTML(show_example(EX_IDS[0]) if EX_IDS else "")
                    pick.change(show_example, pick, ex)

            with gr.Tab("How it works"):
                lead("<b>The whole project on one page.</b> Four stages, from raw Urdu text to a chat assistant.")
                gr.HTML(diagram_html())
                gr.HTML('<h3 class="sec">See what the model actually reads <span class="sub">Models don\'t see words, they see '
                        '<i>tokens</i>. Edit either sentence and watch Qwen cut it into pieces.</span></h3>')
                with gr.Row():
                    en_in = gr.Textbox(TOKEN_PAIRS[0][0], label="English", scale=1)
                    ur_in = gr.Textbox(TOKEN_PAIRS[0][1], label="Urdu", scale=1, rtl=True, elem_classes="bidi")
                tok_out = gr.HTML(tokens_html(*TOKEN_PAIRS[0]))
                gr.Examples(TOKEN_PAIRS, inputs=[en_in, ur_in], label="Or try a pair")
                for box_ in (en_in, ur_in):
                    box_.change(tokens_html, [en_in, ur_in], tok_out, trigger_mode="always_last", show_progress="hidden")
                gr.HTML('<h3 class="sec">Words you will meet <span class="sub">Click any card to open it.</span></h3>')
                gr.HTML(glossary_html())
    return demo


if __name__ == "__main__":
    build().launch(theme=THEME, css=CSS, head=HEAD, server_name="127.0.0.1")
