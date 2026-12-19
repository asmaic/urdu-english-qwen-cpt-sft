# Builds the 60-prompt bilingual evaluation set used for LLM-as-a-Judge (data/eval_prompts.jsonl).
#
#                  Urdu prompt   English prompt
#   QA                 10             10        hand-written by us, with reference answers
#   Summarization      10             10        XL-Sum *test* split (SFT only uses the train split)
#   Translation        10 (ur->en)    10 (en->ur) FLORES-200 *devtest* (SFT only uses dev)
#
# "target" is the language the answer should be in, used for the language-consistency metric.
# run: python src/make_eval_set.py
import json
import random

from prepare_sft import SUM_PROMPT, TRANS_PROMPT, flores, xlsum_rows

QA_UR = [
    ("پاکستان کا قومی شاعر کون ہے؟ ان کی ایک مشہور کتاب کا نام بھی بتائیں۔",
     "علامہ محمد اقبال پاکستان کے قومی شاعر ہیں۔ ان کی مشہور کتابوں میں بانگِ درا، بالِ جبریل اور ضربِ کلیم شامل ہیں۔"),
    ("سطح سمندر پر پانی کتنے درجہ حرارت پر ابلتا ہے؟",
     "سطح سمندر پر پانی 100 درجے سینٹی گریڈ (212 درجے فارن ہائیٹ) پر ابلتا ہے۔"),
    ("ضیائی تالیف (فوٹو سنتھیسس) کیا ہے؟ مختصر وضاحت کریں۔",
     "ضیائی تالیف وہ عمل ہے جس میں سبز پودے سورج کی روشنی، پانی اور کاربن ڈائی آکسائیڈ کی مدد سے اپنی خوراک (گلوکوز) بناتے ہیں اور آکسیجن خارج کرتے ہیں۔ یہ عمل پتوں میں موجود کلوروفل کی مدد سے ہوتا ہے۔"),
    ("ایک کتاب کی قیمت 450 روپے ہے۔ اگر اس پر 20 فیصد رعایت ملے تو کتاب کتنے روپے کی پڑے گی؟",
     "20 فیصد رعایت 90 روپے بنتی ہے، اس لیے کتاب 450 - 90 = 360 روپے کی پڑے گی۔"),
    ("صحت مند رہنے کے لیے تین مشورے دیں۔",
     "1۔ متوازن غذا کھائیں جس میں پھل اور سبزیاں شامل ہوں۔ 2۔ روزانہ کم از کم آدھا گھنٹہ ورزش یا چہل قدمی کریں۔ 3۔ پوری نیند لیں اور پانی زیادہ پئیں۔"),
    ("دریائے سندھ کہاں سے نکلتا ہے اور کس سمندر میں گرتا ہے؟",
     "دریائے سندھ تبت (چین) میں جھیل مانسرور کے قریب سے نکلتا ہے اور پاکستان سے گزر کر کراچی کے قریب بحیرۂ عرب میں گرتا ہے۔"),
    ("موسمیاتی تبدیلی کی دو بڑی وجوہات بتائیں۔",
     "1۔ کوئلہ، تیل اور گیس جلانے سے گرین ہاؤس گیسوں (خاص طور پر کاربن ڈائی آکسائیڈ) کا اخراج۔ 2۔ جنگلات کی کٹائی، جس سے فضا سے کاربن کم جذب ہوتی ہے۔"),
    ("قائداعظم محمد علی جناح کب اور کہاں پیدا ہوئے؟",
     "قائداعظم محمد علی جناح 25 دسمبر 1876 کو کراچی میں پیدا ہوئے۔"),
    ("انٹرنیٹ پر اپنے اکاؤنٹ کو محفوظ رکھنے کے دو طریقے بتائیں۔",
     "1۔ ہر اکاؤنٹ کے لیے مضبوط اور الگ پاس ورڈ رکھیں۔ 2۔ ٹو فیکٹر تصدیق (دو مرحلہ تصدیق) آن کریں اور اپنا پاس ورڈ یا کوڈ کسی کو نہ بتائیں۔"),
    ("کہاوت \"محنت کامیابی کی کنجی ہے\" کا مطلب آسان الفاظ میں سمجھائیں۔",
     "اس کا مطلب ہے کہ کامیابی خود بخود نہیں ملتی، اس کے لیے مسلسل کوشش اور محنت کرنی پڑتی ہے۔ جو شخص محنت کرتا ہے وہی اپنا مقصد حاصل کرتا ہے۔"),
]
QA_EN = [
    ("What is the capital of Australia?", "The capital of Australia is Canberra (not Sydney)."),
    ("Explain in two sentences why the sky looks blue.",
     "Sunlight is scattered by air molecules, and shorter (blue) wavelengths are scattered much more than longer (red) ones; "
     "this is called Rayleigh scattering. So when we look at the sky away from the sun, we mostly see scattered blue light."),
    ("A train travels 180 km in 2 hours. What is its average speed?", "Average speed = 180 km / 2 h = 90 km/h."),
    ("Give three tips for preparing for an exam.",
     "1. Make a study plan and start early instead of cramming. 2. Practise with past papers and test yourself. "
     "3. Sleep well and take short breaks to stay focused."),
    ("What is the difference between weather and climate?",
     "Weather is the short-term state of the atmosphere (today's temperature, rain, wind), while climate is the average "
     "weather of a region over a long period, usually 30 years or more."),
    ("Who wrote the play \"Romeo and Juliet\"?", "William Shakespeare wrote \"Romeo and Juliet\"."),
    ("What does the CPU do in a computer?",
     "The CPU (central processing unit) executes program instructions: it does arithmetic and logic operations and "
     "controls the other parts of the computer. It is often called the brain of the computer."),
    ("Name two renewable sources of energy and one advantage of each.",
     "Solar energy: it is clean and available almost everywhere. Wind energy: it produces no emissions while running and "
     "has low operating costs. (Hydropower, geothermal and biomass are also acceptable.)"),
    ("If today is Monday, what day will it be 10 days from now?",
     "10 days = 1 week + 3 days, so it will be Thursday."),
    ("Why is it important to wash your hands before eating?",
     "Hands carry germs (bacteria and viruses) from things we touch. Washing them with soap before eating stops these "
     "germs from entering the body and helps prevent illnesses such as diarrhoea and flu."),
]


def main():
    rng = random.Random(7)
    items = []
    for lang, qa in (("ur", QA_UR), ("en", QA_EN)):
        for i, (q, a) in enumerate(qa):
            items.append({"id": f"qa-{lang}-{i:02d}", "task": "qa", "lang": lang, "target": lang, "prompt": q, "reference": a})
    for lang in ("ur", "en"):
        rows = rng.sample([r for r in xlsum_rows(lang, "test") if len(r["text"]) <= 1500], 10)
        for i, r in enumerate(rows):
            items.append({"id": f"sum-{lang}-{i:02d}", "task": "summarization", "lang": lang, "target": lang,
                          "prompt": SUM_PROMPT[lang].format(r["text"]), "reference": r["summary"], "source_id": r["id"]})
    rows = rng.sample(flores("devtest"), 20)
    for i, r in enumerate(rows[:10]):
        items.append({"id": f"tr-en2ur-{i:02d}", "task": "translation", "lang": "en", "target": "ur",
                      "prompt": TRANS_PROMPT["en2ur"].format(r["eng_Latn"]), "reference": r["urd_Arab"]})
    for i, r in enumerate(rows[10:]):
        items.append({"id": f"tr-ur2en-{i:02d}", "task": "translation", "lang": "ur", "target": "en",
                      "prompt": TRANS_PROMPT["ur2en"].format(r["urd_Arab"]), "reference": r["eng_Latn"]})
    with open("data/eval_prompts.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} prompts written")


if __name__ == "__main__":
    main()
