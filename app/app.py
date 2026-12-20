# Live demo + results dashboard for the bilingual Urdu-English Qwen2.5-0.5B assistant.
# run: python app/app.py    (then open http://127.0.0.1:7860)
#
# Models are looked up in models/<name> first (downloaded from the Kaggle run), then on the Hugging Face Hub.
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
                      font=dict(family="Inter, sans-serif", size=13, color=P.INK), hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", y=-0.22, x=0, entrywidthmode="fraction", entrywidth=0.25), plot_bgcolor="white", paper_bgcolor="white")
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
                                 marker=dict(size=13, color=cols, line=dict(color="white", width=2)),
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
    stat = lambda v, l: f'<div class="bug-stat"><div class="v">{v}</div><div class="l">{l}</div></div>'
    return f"""<div class="bug">
      <div class="bug-text"><div class="eyebrow">Failure we found and fixed</div>
        <h4>The model that never stopped talking</h4>
        <p>A chat model ends its turn by writing a special token, <code>&lt;|im_end|&gt;</code>. In the base Qwen model that
        token was never trained: its vector is identical to dozens of unused tokens, so it could never be picked, and our
        first fine-tuned models rambled on until the length limit. LoRA cannot fix that, so we also trained those two rows of
        the embedding table and retrained.</p></div>
      <div class="bug-col"><div class="cap">First run</div>{stat(f"{before['stopped']:.0%}", "answers that ended on their own")}
        {stat(f"{before['overall']:.2f}", "judge score / 5")}</div>
      <div class="bug-col fixed"><div class="cap">After the fix</div>{stat(f"{after['stopped']:.0%}", "answers that ended on their own")}
        {stat(f"{after['overall']:.2f}", "judge score / 5")}</div>
    </div>"""


def fig_judge(s):
    tasks = [("qa", "Question answering"), ("summarization", "Summarization"), ("translation", "Translation")]
    fig = go.Figure()
    for m, (label, color) in P.MODELS.items():
        if m not in s["judge"]:
            continue
        j = s["judge"][m]
        ys = [j["by_task"][t] for t, _ in tasks] + [j["overall"]]
        marker = (dict(color="white", line=dict(color=color, width=1.5), pattern=dict(shape="/", fgcolor=color, size=6))
                  if m in P.HATCHED else dict(color=color))
        fig.add_trace(go.Bar(name=label, x=[n for _, n in tasks] + ["All 60 prompts"], y=ys, marker=marker,
                             text=[f"{y:.2f}" for y in ys], textposition="outside",
                             hovertemplate=label + "<br>%{x}: %{y:.2f} / 5<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, yaxis=dict(range=[1, 5.3], title="judge score (1–5)"))
    return style(fig, 360)


def fig_loss(s):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Urdu validation loss during CPT ↓", "English validation loss during CPT ↓"))
    for run, share in (("cpt-50", 50), ("cpt-75", 75), ("cpt-100", 100)):
        L = s["loss"].get(run, {})
        for c, k in enumerate(("eval_urdu_loss", "eval_english_loss"), 1):
            pts = L.get(k, [])
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                     line=dict(color=P.SHARE[share], width=2.5), name=f"{share}% Urdu",
                                     legendgroup=run, showlegend=c == 1,
                                     hovertemplate=f"{share}% Urdu<br>step %{{x}}<br>loss %{{y:.3f}}<extra></extra>"), 1, c)
    fig.update_xaxes(title="training step")
    style(fig, 330)
    fig.update_layout(legend=dict(orientation="h", y=-0.3, x=0.5, xanchor="center"), margin=dict(t=60, b=80))
    return fig


ANSWERS = {
    "q1": '<div class="answer"><b>Answer:</b> more Urdu always lowers Urdu perplexity (6.2 → 5.8 → 5.5), but English only suffers when no '
          'English is replayed: at 100% Urdu, English perplexity rises 11% and ARC-Easy falls 4 points. A 25% English replay keeps English '
          'where it was, so our final model uses 75% Urdu.</div>',
    "q2": '<div class="answer"><b>Answer:</b> for Urdu, yes: after the same SFT, the CPT-first model reads Urdu text much better '
          '(perplexity 6.5 vs 8.4) and scores higher on Urdu prompts and translation (judge table above). But on 60 prompts the overall '
          'judge difference (2.69 vs 2.61) is within noise, and English is the same.</div>',
}


def kpis(s):
    if not s:
        return '<div class="empty">Results appear here after the evaluation run (results/summary.json).</div>'
    ppl, j = s["ppl"], s["judge"]
    ours, inst = j.get("sft-cpt75", {}), j.get("instruct-own-prompt", j.get("instruct", {}))
    drop = 1 - ppl["cpt-75"]["ppl_urdu"] / ppl["base"]["ppl_urdu"]
    tiles = [
        (f'{ppl["base"]["ppl_urdu"]:.1f} → {ppl["cpt-75"]["ppl_urdu"]:.1f}', "Urdu perplexity, base → after CPT",
         f"{drop:.0%} lower: the model reads Urdu with much less surprise"),
        (f'{ours.get("overall", 0):.2f} / 5', "AI-judge score of our assistant",
         f'Qwen-Instruct at its best: {inst.get("overall", 0):.2f} / 5'),
        (f'{ours.get("lang_match", 0):.0%}', "answers in the right language",
         f'Qwen-Instruct at its best: {inst.get("lang_match", 0):.0%}'),
        (f'{s["data"]["sft"]["train/conversations"]:,}', "chat examples used for SFT",
         f'{s["data"]["sft"]["train/lang=ur"] / s["data"]["sft"]["train/conversations"]:.0%} of them in Urdu'),
    ]
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div><div class="h">{h}</div></div>' for v, l, h in tiles) + "</div>"


def table(s):
    rows = ""
    for m, (label, color) in P.MODELS.items():
        if m not in s["judge"]:
            continue
        j, p = s["judge"][m], s["ppl"].get("instruct" if m == "instruct-own-prompt" else m, {})
        bg = f"repeating-linear-gradient(45deg,{color} 0 2px,#fff 2px 4px)" if m in P.HATCHED else color
        rows += (f'<tr><td><span class="dot" style="background:{bg};border:1px solid {color}"></span>{label}</td>'
                 f'<td>{p.get("ppl_urdu", float("nan")):.1f}</td><td>{p.get("ppl_english", float("nan")):.1f}</td>'
                 f'<td>{j["correctness"]:.2f}</td><td>{j["fluency"]:.2f}</td><td>{j["instruction"]:.2f}</td>'
                 f'<td><b>{j["overall"]:.2f}</b></td><td>{j["lang_match"]:.0%}</td><td>{j["stopped"]:.0%}</td></tr>')
    return ('<table class="res"><thead><tr><th>Model</th><th>Urdu PPL ↓</th><th>English PPL ↓</th><th>Correct</th>'
            '<th>Fluent</th><th>Follows instr.</th><th>Judge overall</th><th>Right language</th><th>Stops on its own</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>")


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
    html = (f'<div class="ex-prompt"><div class="cap">Prompt · {g["task"]}</div><div class="bidi">{g["prompt"]}</div></div>'
            f'<div class="ex-ref"><div class="cap">Reference answer</div><div class="bidi">{g["reference"]}</div></div><div class="ex-grid">')
    for m, (label, color) in P.MODELS.items():
        if m not in g:
            continue
        j = EX["judge"].get((m, pid), {})
        score = f'{j["overall"]:.1f} / 5' if "overall" in j else "n/a"
        why = j.get("reason", "")
        html += (f'<div class="ex-card" style="border-top:3px {"dashed" if m in P.HATCHED else "solid"} {color}"><div class="cap">{label}'
                 f'<span class="score">{score}</span></div><div class="bidi">{g[m] or "<i>(empty)</i>"}</div>'
                 f'<div class="why">{why}</div></div>')
    return html + "</div>"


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


def explainer_html():
    cards = "".join(f'<div class="g-card"><div class="g-term">{t}</div><div class="g-def">{d}</div></div>' for t, d in GLOSSARY)
    return f'<div class="diagram">{svg("pipeline.svg")}</div><div class="g-grid">{cards}</div>'


# ---------- layout ----------
CSS = open(os.path.join(ROOT, "app", "style.css"), encoding="utf-8").read()
# Always light: Gradio follows the system's dark mode, but the cards, charts and diagram are designed for a light page.
FORCE_LIGHT = ("<script>(() => { const u = new URL(window.location.href);"
               " if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }"
               " })();</script>")
HEAD = (FORCE_LIGHT + '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Arabic:wght@400;500;600&display=swap" rel="stylesheet">')
THEME = gr.themes.Base(primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.slate, radius_size="md",
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.Font("Noto Sans Arabic"), gr.themes.Font("system-ui"),
                             gr.themes.Font("sans-serif")]).set(
    body_background_fill="#F6F7F9", body_text_color="#334155", body_text_color_subdued="#5B6779",
    block_background_fill="#FFFFFF", block_border_color="#E5E7EB", block_border_width="1px", block_shadow="none",
    block_radius="12px", block_label_text_color="#5B6779", block_title_text_color="#1F2A37",
    border_color_primary="#E5E7EB", border_color_accent="#0F766E", color_accent="#0F766E", color_accent_soft="#EEF7F6",
    button_primary_background_fill="#0F766E", button_primary_background_fill_hover="#115E59",
    button_primary_text_color="#FFFFFF", button_primary_border_color="#0F766E",
    button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_hover="#F9FAFB",
    button_secondary_border_color="#E5E7EB", button_secondary_text_color="#1F2A37",
    input_background_fill="#FFFFFF", input_border_color="#E5E7EB", input_border_color_focus="#0F766E",
    checkbox_background_color_selected="#0F766E", checkbox_border_color_selected="#0F766E",
    slider_color="#0F766E", loader_color="#0F766E")


def build():
    s = summary()
    with gr.Blocks(title="Urdu–English Mini Assistant") as demo:
        gr.HTML("""<header class="hero"><div><div class="eyebrow">CS 417 · Large Language Models · Semester Project</div>
            <h1>Urdu–English Mini Assistant</h1>
            <p>A 0.5-billion-parameter model taught to read Urdu (continual pre-training) and then to chat in Urdu and English
            (instruction tuning). Small enough to run on a laptop.</p></div>
            <div class="hero-ur bidi">اردو اور انگریزی دونوں میں بات کریں</div></header>""")
        with gr.Tabs():
            with gr.Tab("Chat"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        bot = gr.Chatbot(height=470, show_label=False, elem_id="chat", layout="bubble",
                                         placeholder="<div class='ph'>Ask anything in <b>Urdu</b> or <b>English</b>.<br>"
                                                     "<span class='bidi'>کچھ بھی پوچھیں</span></div>")
                        with gr.Row():
                            box = gr.Textbox(placeholder="Type a message… / اپنا پیغام لکھیں", show_label=False, scale=8,
                                             elem_id="msg", rtl=False, autofocus=True)
                            send = gr.Button("Send", variant="primary", scale=1, min_width=90)
                        gr.Examples(EXAMPLES, inputs=box, label="Try one")
                    with gr.Column(scale=1, min_width=260):
                        model = gr.Radio(list(MODELS), value=OURS, label="Model")
                        lang = gr.HTML()
                        with gr.Accordion("Generation settings", open=False):
                            temp = gr.Slider(0, 1.2, value=0.0, step=0.1, label="Temperature (0 = always the same answer)")
                            maxt = gr.Slider(64, 768, value=384, step=32, label="Max new tokens")
                        clear = gr.Button("New conversation", variant="secondary")
                        gr.HTML('<div class="note">The badge above shows which language the model answered in. '
                                'A good bilingual assistant answers Urdu questions in Urdu and English questions in English.</div>')
                send.click(chat, [box, bot, model, temp, maxt], [bot, box, lang])
                box.submit(chat, [box, bot, model, temp, maxt], [bot, box, lang])
                clear.click(lambda: ([], ""), None, [bot, lang])

            with gr.Tab("Compare models"):
                gr.Markdown("Send **one prompt to all three models** and read the answers side by side.")
                with gr.Row():
                    cp = gr.Textbox(placeholder="Prompt in Urdu or English…", show_label=False, scale=8)
                    go_btn = gr.Button("Compare", variant="primary", scale=1, min_width=100)
                gr.Examples(EXAMPLES, inputs=cp, label="Try one")
                outs, badges = [], []
                with gr.Row(equal_height=True):
                    for label in MODELS:
                        with gr.Column(elem_classes="cmp-col"):
                            gr.HTML(f'<div class="cmp-title {"ours" if label == OURS else ""}">{label}</div>')
                            outs.append(gr.Markdown(elem_classes="cmp-out bidi"))
                            badges.append(gr.HTML())
                ctemp = gr.State(0.0)
                cmax = gr.State(320)
                go_btn.click(compare, [cp, ctemp, cmax], outs + badges)
                cp.submit(compare, [cp, ctemp, cmax], outs + badges)

            with gr.Tab("Results"):
                gr.HTML(kpis(s))
                if s:
                    gr.HTML('<h3 class="sec">How good are the answers? <span>LLM-as-a-Judge (Qwen3-14B), 60 bilingual prompts, scores 1–5</span></h3>')
                    gr.Plot(fig_judge(s), show_label=False)
                    gr.HTML(table(s))
                    gr.HTML(bug_panel(s))
                    gr.HTML('<h3 class="sec">Q1 · Does more Urdu cost English? <span>same 12M-token budget, only the mix changes · dashed line = base model before CPT</span></h3>')
                    gr.Plot(fig_q1(s), show_label=False)
                    gr.Plot(fig_loss(s), show_label=False)
                    gr.HTML(ANSWERS["q1"])
                    gr.HTML('<h3 class="sec">Q2 · Does CPT before SFT help? <span>same SFT data and settings, only the starting model differs</span></h3>')
                    gr.HTML(ANSWERS["q2"])
                    gr.HTML('<h3 class="sec">Read the answers yourself <span>every evaluation prompt, every model, with the judge\'s score</span></h3>')
                    pick = gr.Dropdown(EX_IDS, value=EX_IDS[0] if EX_IDS else None, label="Evaluation prompt", filterable=True)
                    ex = gr.HTML(show_example(EX_IDS[0]) if EX_IDS else "")
                    pick.change(show_example, pick, ex)

            with gr.Tab("How it works"):
                gr.HTML(explainer_html())
    return demo


if __name__ == "__main__":
    build().launch(theme=THEME, css=CSS, head=HEAD, server_name="127.0.0.1")
