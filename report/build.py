# Prints report/report.html to report/report.pdf with headless Chrome (A4, no browser header/footer).
# run: python report/build.py
import os
import subprocess
import sys

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
here = os.path.dirname(os.path.abspath(__file__))
src, out = os.path.join(here, "report.html"), os.path.join(here, "report.pdf")
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=10000",
                f"--print-to-pdf={out}", f"file://{src}"], check=True, stderr=subprocess.DEVNULL)
print("wrote", out)
if len(sys.argv) > 1:  # also count pages
    import re
    print("pages:", len(re.findall(rb"/Type\s*/Page[^s]", open(out, "rb").read())))
