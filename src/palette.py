# One palette for the report figures, the dashboard and the demo.
# Built on five swatches: Vanilla Custard #D7D9B1, Old Rose #CEA0AE, Sky Reflection #84ACCE, Deep Mocha #402E2A, Olive #84732B.
# The interface uses the swatches as they are. Chart marks use deeper tones of the same hues, because the swatches are too
# soft to tell apart for colour-blind readers; the chart set below passes the colour-blindness validator on the cream surface.
INK = "#402E2A"        # Deep Mocha: text
MUTED = "#6E5F59"      # secondary text, axes (5.7:1 on the page)
LINE = "#E7E2D3"       # borders, grid
SURFACE = "#FFFDF8"    # cards
SUBTLE = "#FAF8F0"     # page
BRAND = "#6B5D22"      # deep olive: headings and accents in text

URDU = "#857418"       # olive: Urdu, and our final model (CPT -> SFT)
ENGLISH = "#5B8FC7"    # sky: English
ROSE = "#C2667F"       # rose: the direct-SFT model
INSTRUCT = "#5B8FC7"   # sky: official Qwen2.5-0.5B-Instruct
BASE = "#A9A28F"       # untouched base model (context grey)

# Urdu share of the CPT mix, light -> dark (sequential, one hue: olive)
SHARE = {0: BASE, 50: "#C2B65F", 75: URDU, 100: "#4F4510"}
HATCHED = {"instruct-own-prompt"}  # same model as "instruct": same hue, texture tells them apart

MODELS = {  # key -> (label, colour)
    "base": ("Qwen2.5-0.5B (base)", BASE),
    "instruct": ("Qwen-Instruct, our system prompt", INSTRUCT),
    "instruct-own-prompt": ("Qwen-Instruct, its own system prompt", INSTRUCT),  # control run, drawn hatched
    "sft-direct": ("Direct SFT", ROSE),
    "sft-cpt75": ("CPT → SFT (ours)", URDU),
}
