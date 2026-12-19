# urdu text normalization (from Assignment 1, unchanged)
# same word can be typed with different unicode characters that look the same,
# so we map them to one form before training the tokenizer
import re
import unicodedata

# arabic letters -> urdu letters
CHAR_MAP = {
    "ي": "ی",  # arabic yeh -> urdu yeh
    "ى": "ی",  # alef maksura -> urdu yeh
    "ك": "ک",  # arabic kaf -> urdu kaf
    "ه": "ہ",  # arabic heh -> gol heh (do chashmi heh is left alone)
    "ە": "ہ",  # ae -> gol heh
    "ـ": "",        # tatweel
}
# all digits -> 0-9
for i in range(10):
    CHAR_MAP[chr(0x0660 + i)] = str(i)  # arabic digits
    CHAR_MAP[chr(0x06F0 + i)] = str(i)  # urdu digits

# invisible chars -> removed (soft hyphen, zwsp, zwj, lrm, rlm, bom, bidi controls)
for cp in [0x00AD, 0x061C, 0x200B, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF,
           *range(0x202A, 0x202F), *range(0x2066, 0x206A)]:
    CHAR_MAP[chr(cp)] = ""
# tabs and other kinds of spaces -> normal space
for cp in [0x0009, 0x000B, 0x000C, 0x00A0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000]:
    CHAR_MAP[chr(cp)] = " "
# control chars -> removed (keep \n)
for cp in [*range(0x00, 0x09), *range(0x0E, 0x20), 0x7F, *range(0x80, 0xA0)]:
    CHAR_MAP[chr(cp)] = ""
TABLE = str.maketrans(CHAR_MAP)

ZWNJ = "‌"
PRESENTATION_FORMS = re.compile("[ﭐ-﷿ﹰ-﻾]+")
ZWNJ_RUNS = re.compile(ZWNJ + "{2,}")
# zwnj only makes sense between two letters
LETTER = r"[^\W\d_]"
ZWNJ_STRAY = re.compile(rf"(?<!{LETTER}){ZWNJ}|{ZWNJ}(?!{LETTER})")
SPACES = re.compile(r" {2,}")
BLANK_LINES = re.compile(r"\n{2,}")


def normalize(text: str) -> str:
    # presentation forms (old fonts / pdfs) -> normal letters
    text = PRESENTATION_FORMS.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    # nfc, e.g. alef + madda -> alef madda
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").translate(TABLE)
    # keep zwnj inside words, remove repeated or stray ones
    text = ZWNJ_RUNS.sub(ZWNJ, text)
    text = ZWNJ_STRAY.sub("", text)
    # clean up spaces and empty lines
    text = SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return BLANK_LINES.sub("\n", text).strip("\n")


if __name__ == "__main__":
    # small tests
    checks = [
        ("علي", "علی"),                         # arabic yeh
        ("موسى", "موسی"),             # alef maksura
        ("كتاب", "کتاب"),             # arabic kaf
        ("الله", "اللہ"),             # arabic heh
        ("بھائی", "بھائی"), # do chashmi heh stays
        ("کــتاب", "کتاب"), # tatweel
        ("﻿پاک‏", "پاک"),             # bom, rlm
        ("ﺳﻼﻡ", "سلام"),                   # presentation forms
        ("آ", "آ"),                                           # alef + madda
        ("ۂ", "ۂ"),                                           # heh + hamza
        ("۲۰۲۴ ٢٠", "2024 20"),                 # digits
        ("نی‌‌م", "نی‌م"),       # double zwnj
        ("‌لفظ‌ ا", "لفظ ا"),  # stray zwnj
        ("a   b\r\n\n\n c\t", "a b\nc"),                            # spaces
        ("", ""),
    ]
    for inp, want in checks:
        got = normalize(inp)
        assert got == want, (inp.encode("unicode_escape"), got.encode("unicode_escape"))
    print(f"all {len(checks)} tests passed")
