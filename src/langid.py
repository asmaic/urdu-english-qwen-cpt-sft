# Which language is an answer written in? Used for the language-consistency metric and the demo badge.
# Urdu and Arabic share a script, so letters that exist in only one of them decide between the two.
import regex

ARABIC_SCRIPT = regex.compile(r"[؀-ۿݐ-ݿ]")
LATIN = regex.compile(r"[A-Za-z]")
URDU_ONLY = regex.compile(r"[ٹڈڑںےۓہھگچپژکیۂۃ]")
ARABIC_ONLY = regex.compile(r"[ةيكىه]")


def detect(text):
    """'ur', 'en', 'ar' or '-' (no letters)."""
    a, l = len(ARABIC_SCRIPT.findall(text)), len(LATIN.findall(text))
    if a + l == 0:
        return "-"
    if l > a:
        return "en"
    return "ar" if len(ARABIC_ONLY.findall(text)) > len(URDU_ONLY.findall(text)) else "ur"


NAMES = {"ur": "Urdu", "en": "English", "ar": "Arabic", "-": ""}

if __name__ == "__main__":
    assert detect("پاکستان کا دارالحکومت اسلام آباد ہے۔") == "ur"
    assert detect("مرحباً، كيف يمكنني مساعدتك اليوم؟") == "ar"
    assert detect("The capital is Islamabad.") == "en"
    assert detect("") == "-" and detect("123") == "-"
    print("langid ok")
