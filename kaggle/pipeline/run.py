# Kaggle runner: the whole GPU part of the project in one session on 2x T4.
# Two training chains run in parallel (one per GPU), then evaluation runs on the results.
#   GPU 0: CPT 75% Urdu (main)  ->  SFT on top of it ("CPT -> SFT")
#   GPU 1: SFT on the untouched base ("direct SFT")  ->  CPT 100% Urdu  ->  CPT 50% Urdu   (ablation, question 1)
# Every step writes to /kaggle/working/out/<run>; failures are logged and do not stop the other steps.
import glob
import os
import subprocess
import sys

PIP = ["transformers==5.27.1", "peft==0.22.0", "trl==1.20.0", "accelerate", "datasets", "bitsandbytes", "datasketch"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], check=True)


def find(marker):
    hits = glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
    assert hits, f"{marker} not found under /kaggle/input"
    return os.path.dirname(hits[0])


SRC = find("train_cpt.py")                     # code dataset: src/*.py + eval_prompts.jsonl
PROMPTS = f"{find('eval_prompts.jsonl')}/eval_prompts.jsonl"
CPT = find("urdu_train.jsonl")                 # data dataset: CPT jsonl files
SFT = find("sft_stats.json")                   # data dataset: SFT train/val jsonl (same folder, no name clashes)
OUT = "/kaggle/working/out"
RES = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RES, exist_ok=True)
TOKENS = int(os.environ.get("CPT_TOKENS", 12_000_000))
EPOCHS = os.environ.get("SFT_EPOCHS", "2")
py = f"{sys.executable} {SRC}"
cpt = lambda r, name: f"{py}/train_cpt.py --data {CPT} --urdu-ratio {r} --tokens {TOKENS} --out {OUT}/{name}"
sft = lambda base, name: f"{py}/train_sft.py --base {base} --data {SFT} --epochs {EPOCHS} --out {OUT}/{name}"

chains = {
    0: [cpt(0.75, "cpt-75"), sft(f"{OUT}/cpt-75/merged", "sft-cpt75")],
    1: [sft("Qwen/Qwen2.5-0.5B", "sft-direct"), cpt(1.0, "cpt-100"), cpt(0.5, "cpt-50")],
}
procs = []
for gpu, steps in chains.items():
    # "; " not "&&": a failed step is logged but the chain goes on (steps that need it will fail loudly too)
    script = "; ".join(f"echo '>>> {s}'; {s}" for s in steps)
    log = open(f"{RES}/train_gpu{gpu}.log", "w")
    procs.append(subprocess.Popen(script, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false"}))
for p in procs:
    p.wait()
for gpu in chains:
    print(f"===== GPU {gpu} log tail =====")
    print("".join(open(f"{RES}/train_gpu{gpu}.log").readlines()[-15:]), flush=True)

models = {"base": "Qwen/Qwen2.5-0.5B", "instruct": "Qwen/Qwen2.5-0.5B-Instruct",
          "cpt-50": f"{OUT}/cpt-50/merged", "cpt-75": f"{OUT}/cpt-75/merged", "cpt-100": f"{OUT}/cpt-100/merged",
          "sft-direct": f"{OUT}/sft-direct/merged", "sft-cpt75": f"{OUT}/sft-cpt75/merged"}
models = {k: v for k, v in models.items() if not v.startswith("/") or os.path.exists(v)}  # skip failed runs
flags = lambda names: " ".join(f"--model {n}={models[n]}" for n in names if n in models)
gen_models = ["base", "instruct", "sft-direct", "sft-cpt75"]
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
steps = [
    f"{py}/eval_ppl.py {flags(models)} --data {CPT} --out {RES}/ppl.json",
    f"{py}/eval_generate.py {flags(gen_models)} --prompts {PROMPTS} --out {RES}/generations",
    f"CUDA_VISIBLE_DEVICES=0,1 {py}/eval_judge.py --gen {RES}/generations --out {RES}/judge.jsonl",
]
for s in steps:
    print(">>>", s, flush=True)
    r = subprocess.run(s, shell=True, env=env, stdout=open(f"{RES}/eval.log", "a"), stderr=subprocess.STDOUT)
    print("exit", r.returncode, flush=True)
print("".join(open(f"{RES}/eval.log").readlines()[-30:]))
# training logs (loss curves) next to the results, so one download has everything for the report
for f in glob.glob(f"{OUT}/*/train_log.json"):
    os.system(f"cp {f} {RES}/train_log_{f.split('/')[-2]}.json")
