# One palette for the report figures, the dashboard and the demo.
# Categorical slots checked with a colour-blindness validator (all pairs pass on white).
INK = "#0F172A"        # text
MUTED = "#475569"      # secondary text, axes
LINE = "#E2E8F0"       # borders, grid
SURFACE = "#FFFFFF"
SUBTLE = "#F8FAFC"     # panels
BRAND = "#005F73"      # headings, accents

URDU = "#0A9396"       # Urdu data, and our final model (CPT -> SFT)
ENGLISH = "#EE6C2B"    # English data, and the direct-SFT model
INSTRUCT = "#6D5BD0"   # official Qwen2.5-0.5B-Instruct
BASE = "#94A3B8"       # untouched base model (context gray)

# Urdu share of the CPT mix, light -> dark (sequential, one hue)
SHARE = {0: BASE, 50: "#7FC8C9", 75: URDU, 100: "#005F73"}
HATCHED = {"instruct-own-prompt"}  # same model as "instruct": same hue, texture tells them apart

MODELS = {  # key -> (label, colour)
    "base": ("Qwen2.5-0.5B (base)", BASE),
    "instruct": ("Qwen-Instruct, our system prompt", INSTRUCT),
    "instruct-own-prompt": ("Qwen-Instruct, its own system prompt", INSTRUCT),  # control run, drawn hatched
    "sft-direct": ("Direct SFT", ENGLISH),
    "sft-cpt75": ("CPT → SFT (ours)", URDU),
}
