# Documentation review (Fatima)

Notes from proofreading `report/report.pdf`, `README.md`, `docs/DATA_CARD.md` and `docs/MODEL_CARD.md`, the check of the
Urdu QA set, and the failure cases for the report and slides. Small, safe fixes to the README and the two cards are
already made in this branch; everything for the report is a suggestion, because the report layout is Asma's.

Every number below was checked against `results/summary.json`, `results/generations/` and `results/judge.jsonl`.

## 1. Human check of the judge

Fatima scored all 30 blind answers in `results/human_check.csv` (correctness, fluency and instruction, 1–5 each; the
human score is their mean, like the judge's overall). The per-criterion scores are in the `notes` column. Agreement,
computed with `human_check()` from `src/make_figures.py` and stored in `results/summary.json` under `human_check`:

| | Value |
|---|---|
| answers within 1 point of the judge | **23 of 30 (77%)** |
| Spearman rank correlation | **0.75** |
| mean score, judge vs human | 2.06 vs 2.27 |

The three biggest disagreements:
- row 12 (Direct SFT, hand-washing): judge 4.7, human 2.0. The answer is fluent but adds diseases not linked to
  hand-washing before eating; the judge noticed and still gave 4.7.
- row 26 (base model, weather vs climate): judge 5.0, human 3.0. The first sentence is right, then the answer runs on into
  an unrelated "you are a chemical engineer" role-play. The judge ignored the run-on.
- row 20 (base model, Urdu → English): judge 1.0, human 3.0. The answer copies the Urdu sentence instead of translating it.

Suggested text for the report, section 7, first bullet (replacing the last sentence):

> We scored a blind sample of 30 answers ourselves (`results/human_check.csv`). Our scores were within one point of the
> judge's on 23 of 30 answers (Spearman ρ = 0.75), and on average slightly higher (2.27 vs 2.06), so the judge is not
> more lenient overall; its worst misses were fluent answers that ran on into unrelated text or added wrong details.

Note: `python src/make_figures.py` could not be run in full here because it downloads the Qwen tokenizer, so only the
`human_check` entry of `summary.json` was updated. Running the script normally gives the same numbers.

## 2. Urdu QA set (`QA_UR` in `src/make_eval_set.py`)

All ten questions are clear and all ten reference answers are factually correct (Iqbal and his books, 100 °C / 212 °F,
photosynthesis, 450 − 90 = 360, the Indus, causes of climate change, Jinnah born 25 December 1876 in Karachi, account
security, the meaning of the saying). Spelling is correct throughout, with one exception and two optional polish points:

| # | What | Suggestion |
|---|---|---|
| 5 (Indus) | **Spelling:** جھیل مانسرور | جھیل **مانسروور** (Mansarovar has two و) |
| 5 (Indus) | precision: the Indus reaches the sea near Thatta / Keti Bandar, about 100 km from Karachi | optional: ٹھٹھہ کے قریب بحیرۂ عرب میں گرتا ہے |
| 1 (boiling) | کتنے درجہ حرارت پر is colloquial | optional: کس درجۂ حرارت پر ; سطحِ سمندر with the izafat |

**Not changed in the code on purpose.** All five models were already answered and judged with these exact prompts and
references, which are also stored in `data/eval_prompts.jsonl`, `results/generations/*.jsonl` and `results/judge.jsonl`.
Editing `make_eval_set.py` now would make the code disagree with the results. None of the three points changes what a
correct answer is, so they cannot have changed any score. If we re-run the evaluation later, apply the spelling fix first.

## 3. Failure cases (for the report's Table 5 and the slides)

These four are all from **our** models, which the current Table 5 mostly is not (two of its five rows are Direct SFT or
Qwen-Instruct). Suggestion: keep the "never stopped talking" section as it is, and use these four as Table 5, or add
case B and C to the existing table.

**A. Wrong facts, perfect Urdu** (`qa-ur-00`, `qa-ur-07`; both SFT models)
Asked for Pakistan's national poet, both models answer *محمد علی جناح* ("Muhammad Ali Jinnah"; ours adds a book called
"Election"); asked when Jinnah was born, it answers *1947*. The Urdu is fluent (judge fluency 5) but both facts are wrong
(correctness 1): the model reaches for the most familiar Pakistani name and date. CPT improved how it writes Urdu, not
what it knows, and correctness is the weakest score for every model (1.93 / 5 for ours).

**B. Correct translation, wrong language** (`tr-en2ur-04`; both SFT models)
Asked to translate "Internal poisoning may not be immediately apparent…" into Urdu, both models answer with a fluent,
essentially correct translation into **Chinese** (内部中毒可能不会立即显现…). Qwen was pre-trained heavily on Chinese, and
for this medical sentence that habit wins. It is our models' only wrong-language answer out of 60, so it is the one miss
behind "98% in the right language".

**C. Repetition loop** (`sum-ur-08`, CPT → SFT)
Summarizing an Urdu cricket report on a Zimbabwe Test match, the model writes *زمبابوے کی ٹیم کے دوسرے ٹیم کے ساتھ…* and then repeats
*ٹیم کے ساتھ چھوٹے ہوئے* until the 384-token limit (judge 1.0), even though generation uses a repetition penalty of 1.1.
With greedy decoding, once a phrase repeats it becomes the most likely continuation again. This is rare for our model (one
clear case in 60) but was the base model's normal behaviour.

**D. Invented details, and a lenient judge** (`qa-en-00`, CPT → SFT)
"What is the capital of Australia?" → "The capital of Australia is Canberra. It was originally named Sydney but was
renamed Canberra after the 1901 Commonwealth Games held there…" The first sentence is right and the rest is invented,
yet the judge gave 4.3 / 5 (correctness 3, fluency 5, instruction 5). Because the overall score is the mean of three
criteria, fluent answers with made-up details are over-rewarded, which is why the human check matters.

## 4. Report (`report/report.pdf`): suggestions

The numbers all check out against `results/summary.json`. These are clarity points, mostly for a classmate without an ML
background.

**Terms used before they are explained.** The "In plain words" boxes are great; these terms appear with no explanation:

| Term | First use | One-line explanation to add |
|---|---|---|
| perplexity | key-figure cards, page 1 | how "surprised" the model is by real text; lower is better (roughly how many next words it hesitates between) |
| ARC-Easy | Table 4 | a multiple-choice school-science test in English, used to check English knowledge is not lost |
| 95% CI, paired bootstrap | section 4 | the range the true difference very likely lies in; if it includes 0, the difference could be chance |
| tokens | Table 2 | the word pieces a model reads; Qwen splits an Urdu word into about 3 |
| LoRA | Table 3 (explained only after the table) | move the "Why these choices" sentence on LoRA before Table 3, or add "(small add-on matrices)" in the table |
| embedding row, tied embeddings | section 6 | add a plain-words box: "every token has a vector the model reads and writes with; the stop token's vector was never trained, so the model never chose to stop" |
| MinHash LSH, Jaccard | section 2 | "a fast way to find documents that share 80% or more of their word sequences" |

**Other points**

1. **Table 4, "Qwen-Instruct, its own prompt" row:** the perplexity and ARC-Easy cells are blank. A reader may think they
   are missing. Write "same model as above" across them, or add to the caption that a system prompt does not change
   perplexity or ARC-Easy.
2. **Section 4, "59 times out of 60":** name the one miss (the Chinese translation, case B above). It is a nice detail and
   makes the claim easier to trust.
3. **Section 5, Q1 answer box:** "for 0.27 points of Urdu perplexity" — add "(5.8 at 75% vs 5.5 at 100% Urdu)" so the
   reader knows which two runs are compared.
4. **Section 5, Q1:** "ARC-Easy falls from 62.5% to 58.4%" compares with the 75% run, not the base model (58.6%). Say
   "from 62.5% (75% run) to 58.4%", otherwise it reads as if Urdu CPT dropped ARC-Easy below the base model.
5. **Section 6, Table 5:** see section 3 above. The current "wrong language" row is Qwen-Instruct's Persian answer; our own
   model's Chinese answer is a stronger example for our report. Keep the Persian point in Limitations, where it already is.
6. **Section 7:** add the human-check result (suggested text in section 1 above).
7. **Header:** "Models huggingface.co/asmaimran" — link to the final model directly
   (`huggingface.co/asmaimran/qwen2.5-0.5b-urdu-english-cpt-sft`) so a reader lands on the right page.
8. **Contributions (section 8):** fine as written once the human check and failure analysis are in.

## 5. README, data card, model card: what this branch changes

**README.md**
- Q1 bullet: made clear that 62.5% → 58.4% compares the 75% and 100% runs, not the base model.
- Added a short "Words used in this project" section (perplexity, tokens, CPT, SFT, LoRA, replay, ARC-Easy, judge,
  confidence interval), taken from the demo's glossary plus four new entries, so a classmate can read the results table.

**docs/DATA_CARD.md**
- Validation row: explains the 15 dropped validation documents (12 near-copies of training documents, 3 too short or
  not Urdu after cleaning). Before, the card only explained 12.
- Training subset: added how much of it the main run actually reads (9 M Urdu tokens ≈ 2.9 M words), since the table's
  25.3 M words could be read as the training amount.

**docs/MODEL_CARD.md**
- Limitations: added the two concrete failure types seen in evaluation (confident wrong facts in fluent Urdu; one
  translation answered in Chinese) and that the judge score rewards fluency.
- `{user}` in the card is a template that `src/push_to_hub.py` fills in on upload; left as is.
