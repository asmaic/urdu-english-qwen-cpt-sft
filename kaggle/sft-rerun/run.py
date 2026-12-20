# Kaggle session 2: both SFT runs again, now with the <|im_start|>/<|im_end|> embedding rows trainable (see train_sft.py),
# then re-evaluation of the two SFT models. Everything else (the three CPT runs, base/Instruct answers) is reused
# from session 1 (kernel asmaimranc/uq-pipeline, mounted as input).
#   GPU 0: SFT on the merged cpt-75 model ("CPT -> SFT")      GPU 1: SFT on the untouched base ("direct SFT")
# Resumable: an SFT model already finished by an earlier version of this script (kernel input uq-sft-rerun or
# uq-sft-finish) is reused instead of trained again.
import glob
import os
import subprocess
import sys

PIP = ["transformers==5.27.1", "peft==0.22.0", "trl==1.20.0", "accelerate", "datasets", "bitsandbytes"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], check=True)


def find(marker):
    hits = glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
    assert hits, f"{marker} not found under /kaggle/input"
    return os.path.dirname(hits[0])


def finished(run):
    hits = [h for h in glob.glob(f"/kaggle/input/**/out/{run}/merged/config.json", recursive=True)
            if "uq-sft-rerun" in h or "uq-sft-finish" in h]  # never the session-1 models (they lack the fix)
    return os.path.dirname(hits[0]) if hits else None


SRC = find("train_sft.py")
PROMPTS = f"{find('eval_prompts.jsonl')}/eval_prompts.jsonl"
CPT = find("urdu_train.jsonl")
SFT = find("sft_stats.json")
CPT75 = find("cpt-75/merged/config.json")                  # session 1: merged cpt-75 model
S1_RES = find("generations/base.jsonl").rsplit("/generations", 1)[0]
OUT, RES = "/kaggle/working/out", "/kaggle/working/results"
os.makedirs(f"{RES}/generations", exist_ok=True)
py = f"{sys.executable} {SRC}"

runs = {"sft-cpt75": (0, CPT75), "sft-direct": (1, "Qwen/Qwen2.5-0.5B")}
models, procs = {}, []
for name, (gpu, base) in runs.items():
    models[name] = finished(name)
    if models[name]:
        print(f"{name}: reusing {models[name]}", flush=True)
        continue
    models[name] = f"{OUT}/{name}/merged"
    cmd = f"{py}/train_sft.py --base {base} --data {SFT} --out {OUT}/{name}"
    procs.append(subprocess.Popen(cmd, shell=True, stdout=open(f"{RES}/train_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false"}))
for p in procs:
    p.wait()
for f in sorted(glob.glob(f"{RES}/train_gpu*.log")):
    print(f"===== {f} =====\n" + "".join(open(f).readlines()[-6:]), flush=True)
missing = [n for n, path in models.items() if not os.path.exists(f"{path}/config.json")]
assert not missing, f"training failed: {missing}"

# base and Instruct answers do not change: reuse them so all four models are judged in the same run
for m in ("base", "instruct"):
    os.system(f"cp {S1_RES}/generations/{m}.jsonl {RES}/generations/")
flags = " ".join(f"--model {n}={p}" for n, p in models.items())
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
for s in [f"{py}/eval_ppl.py {flags} --data {CPT} --out {RES}/ppl_sft.json",
          f"{py}/eval_generate.py {flags} --prompts {PROMPTS} --out {RES}/generations",
          f"CUDA_VISIBLE_DEVICES=0,1 {py}/eval_judge.py --gen {RES}/generations --out {RES}/judge.jsonl"]:
    print(">>>", s, flush=True)
    r = subprocess.run(s, shell=True, env=env, stdout=open(f"{RES}/eval.log", "a"), stderr=subprocess.STDOUT)
    print("exit", r.returncode, flush=True)
print("".join(open(f"{RES}/eval.log").readlines()[-12:]))
for f in glob.glob("/kaggle/input/**/out/sft-*/train_log.json", recursive=True) + glob.glob(f"{OUT}/*/train_log.json"):
    if "uq-sft-rerun" in f or "uq-sft-finish" in f or f.startswith(OUT):
        os.system(f"cp {f} {RES}/train_log_{f.split('/')[-2]}.json")
