"""
Compare speech-to-text models from DIFFERENT families, with statistics.

Families covered:
  Whisper (OpenAI)            - encoder-decoder transformer
  wav2vec 2.0 (Meta)          - CTC
  MMS-1b-all (Meta)           - CTC, 1,000+ languages
  Granite Speech (IBM)        - Conformer + LLM decoder
  IndicConformer (AI4Bharat)  - CTC and RNN-T for 22 Indian languages

For every model it reports:
  WER, CER, 95% bootstrap confidence interval, speed (RTFx),
  and paired significance tests against a baseline (bootstrap + Wilcoxon,
  with Holm correction because many models are compared at once).

Install (notebook: put ! in front):
  pip install torch transformers datasets jiwer librosa soundfile scipy numpy pandas matplotlib accelerate
Optional, for IndicConformer if it complains:
  pip install onnxruntime

Examples:
  python compare_asr_models.py                              # English, LibriSpeech, default models
  python compare_asr_models.py --language ta --csv my.csv   # Tamil on your own data
  python compare_asr_models.py --all                        # every model that supports the language
  python compare_asr_models.py --models whisper-large-v3 mms-1b-all
In a notebook, just call main() or main(["--n", "50", "--language", "ta", "--csv", "my.csv"]).
"""

import argparse
import gc
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import librosa
import jiwer
from scipy.stats import wilcoxon
import unicodedata

SR = 16000
BASELINE = "whisper-large-v3"


def normalizer(text):
    """Lowercase and strip punctuation. Keeps letters, digits and combining marks (Tamil, Hindi, ...)."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = "".join(c if (c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M")) else " "
                   for c in text)
    return " ".join(text.split())


CUDA = torch.cuda.is_available()

INDIC = {"as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni",
         "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur"}
MMS_LANG = {"en": "eng", "ta": "tam", "hi": "hin", "te": "tel", "ml": "mal", "kn": "kan",
            "bn": "ben", "mr": "mar", "gu": "guj", "ur": "urd", "pa": "pan",
            "fr": "fra", "de": "deu", "es": "spa"}

# ----------------------------------------------------------------------
# MODEL REGISTRY  (name -> settings).  langs: set of supported codes or "*"
# default=True means it runs without --all or --models
# ----------------------------------------------------------------------
REGISTRY = {
    "whisper-tiny":            dict(backend="hf",     id="openai/whisper-tiny",               langs="*",              default=False, multi=True),
    "whisper-small":           dict(backend="hf",     id="openai/whisper-small",              langs="*",              default=False, multi=True),
    "whisper-large-v3":        dict(backend="hf",     id="openai/whisper-large-v3",           langs="*",              default=True, multi=True),
    "whisper-large-v3-turbo":  dict(backend="hf",     id="openai/whisper-large-v3-turbo",     langs="*",              default=True, multi=True),
    "distil-whisper-large-v3": dict(backend="hf",     id="distil-whisper/distil-large-v3",    langs={"en"},           default=False, multi=False),
    "wav2vec2-large":          dict(backend="hf",     id="facebook/wav2vec2-large-960h-lv60-self", langs={"en"},      default=True, ctc=True),
    "mms-1b-all":              dict(backend="mms",    id="facebook/mms-1b-all",               langs=set(MMS_LANG),    default=True),
    "granite-speech-3.3-2b":   dict(backend="granite", id="ibm-granite/granite-speech-3.3-2b", langs={"en"},          default=True),
    "indic-conformer-ctc":     dict(backend="indic",  id="ai4bharat/indic-conformer-600m-multilingual", decode="ctc",  langs=INDIC, default=True),
    "indic-conformer-rnnt":    dict(backend="indic",  id="ai4bharat/indic-conformer-600m-multilingual", decode="rnnt", langs=INDIC, default=True),
}


def cleanup():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# BACKENDS: each returns (list_of_texts, seconds_taken)
# ----------------------------------------------------------------------
def run_hf(e, audios, lang, batch):
    from transformers import pipeline
    mid = e["id"]
    is_whisper = "whisper" in mid.lower()
    pipe = pipeline("automatic-speech-recognition", model=mid,
                    device=0 if CUDA else -1,
                    torch_dtype=torch.float16 if CUDA else torch.float32,
                    chunk_length_s=30 if (is_whisper or e.get("ctc")) else None)
    gen = {}
    if is_whisper and e.get("multi", True):
        gen = {"task": "transcribe", "language": lang}
    kw = {"generate_kwargs": gen} if gen else {}
    inputs = [{"raw": a, "sampling_rate": SR} for a in audios]
    pipe(dict(inputs[0]), **kw)  # warm-up (copy so preprocess doesn't pop keys from inputs[0])
    t = time.time()
    out = pipe([dict(x) for x in inputs], batch_size=batch, **kw)
    sec = time.time() - t
    del pipe
    return [o["text"] for o in out], sec


def run_mms(e, audios, lang, batch):
    from transformers import Wav2Vec2ForCTC, AutoProcessor
    code = MMS_LANG[lang]
    proc = AutoProcessor.from_pretrained(e["id"])
    model = Wav2Vec2ForCTC.from_pretrained(e["id"])
    proc.tokenizer.set_target_lang(code)
    model.load_adapter(code)
    model = model.to("cuda" if CUDA else "cpu").eval()

    def one(a):
        x = proc(a, sampling_rate=SR, return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = torch.argmax(model(**x).logits, dim=-1)[0]
        return proc.decode(ids)

    one(audios[0])  # warm-up
    t = time.time()
    texts = [one(a) for a in audios]
    sec = time.time() - t
    del model
    return texts, sec


def run_granite(e, audios, lang, batch):
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    dev = "cuda" if CUDA else "cpu"
    proc = AutoProcessor.from_pretrained(e["id"])
    tok = proc.tokenizer
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        e["id"], torch_dtype=torch.bfloat16 if CUDA else torch.float32).to(dev).eval()
    chat = [{"role": "user", "content": "<|audio|>can you transcribe the speech into a written format?"}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    def one(a):
        wav = torch.tensor(a).unsqueeze(0)
        x = proc(prompt, wav, device=dev, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens=300, do_sample=False, num_beams=1)
        new = out[0, x["input_ids"].shape[-1]:]
        return tok.decode(new, add_special_tokens=False, skip_special_tokens=True)

    one(audios[0])  # warm-up
    t = time.time()
    texts = [one(a) for a in audios]
    sec = time.time() - t
    del model
    return texts, sec


def run_indic(e, audios, lang, batch):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(e["id"], trust_remote_code=True)  # runs on CPU
    mode = e["decode"]

    def one(a):
        out = model(torch.tensor(a).unsqueeze(0), lang, mode)
        return out if isinstance(out, str) else str(out[0])

    one(audios[0])  # warm-up
    t = time.time()
    texts = [one(a) for a in audios]
    sec = time.time() - t
    del model
    return texts, sec


BACKENDS = {"hf": run_hf, "mms": run_mms, "granite": run_granite, "indic": run_indic}


# ----------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------
def load_librispeech(n):
    from datasets import load_dataset
    ds = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    audios, refs = [], []
    for ex in ds:
        a = ex["audio"]["array"].astype(np.float32)
        sr = ex["audio"]["sampling_rate"]
        if sr != SR:
            a = librosa.resample(a, orig_sr=sr, target_sr=SR)
        audios.append(a)
        refs.append(ex["text"])
        if len(audios) >= n:
            break
    return audios, refs


def load_audio_file(path):
    """Load any audio or video file as 16 kHz mono float32.
    Uses the FFmpeg bundled with the imageio-ffmpeg package, so no system FFmpeg is needed."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return librosa.load(path, sr=SR)[0]
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "audio.wav")
    try:
        subprocess.run([ffmpeg, "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return librosa.load(out, sr=SR)[0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_csv(path, n):
    df = pd.read_csv(path).head(n)
    audios = [load_audio_file(p) for p in df["audio_path"]]
    return audios, df["reference"].astype(str).tolist()


# ----------------------------------------------------------------------
# STATISTICS
# ----------------------------------------------------------------------
def word_errors(refs, hyps):
    errs, lens = [], []
    for r, h in zip(refs, hyps):
        o = jiwer.process_words(r, h)
        errs.append(o.substitutions + o.deletions + o.insertions)
        lens.append(o.substitutions + o.deletions + o.hits)
    return np.array(errs), np.array(lens)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarize(results, baseline, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(results[baseline]["errs"])
    idx = rng.integers(0, n, size=(n_boot, n))  # same resamples for every model = paired
    boot = {k: r["errs"][idx].sum(1) / r["lens"][idx].sum(1) for k, r in results.items()}
    wer = {k: r["errs"].sum() / r["lens"].sum() for k, r in results.items()}

    rows = []
    for k, r in results.items():
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        row = {"model": k, "WER_%": 100 * wer[k], "CI95_low_%": 100 * lo,
               "CI95_high_%": 100 * hi, "CER_%": 100 * r["cer"], "RTFx": r["rtfx"]}
        if k != baseline:
            d = boot[k] - boot[baseline]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            row["diff_vs_base_%"] = 100 * (wer[k] - wer[baseline])
            row["p_bootstrap"] = min(max(p, 1 / n_boot), 1.0)
            try:
                row["p_wilcoxon"] = wilcoxon(r["errs"] / r["lens"],
                                             results[baseline]["errs"] / results[baseline]["lens"]).pvalue
            except ValueError:
                row["p_wilcoxon"] = 1.0
        rows.append(row)
    df = pd.DataFrame(rows)

    mask = df["model"] != baseline
    df.loc[mask, "p_holm"] = holm(df.loc[mask, "p_bootstrap"].values)
    verdict = []
    for _, r in df.iterrows():
        if r["model"] == baseline:
            verdict.append("baseline")
        elif r["p_holm"] < 0.05:
            verdict.append("significantly better" if r["diff_vs_base_%"] < 0 else "significantly worse")
        else:
            verdict.append("no significant difference")
    df["verdict_vs_baseline"] = verdict
    return df.sort_values("WER_%").reset_index(drop=True)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--csv", help="CSV with columns audio_path,reference")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--language", default="en")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--all", action="store_true", help="run every model that supports the language")
    args, _ = ap.parse_known_args(argv)  # ignores notebook's extra arguments

    lang = args.language
    if args.models:
        names = args.models
    else:
        names = [k for k, v in REGISTRY.items() if v["default"] or args.all]
    chosen = []
    for k in names:
        e = REGISTRY[k]
        if e["langs"] != "*" and lang not in e["langs"]:
            print(f"Skipping {k}: does not support language '{lang}'")
            continue
        chosen.append(k)
    if BASELINE not in chosen:
        chosen.insert(0, BASELINE)

    print("Loading test data...")
    audios, refs_raw = load_csv(args.csv, args.n) if args.csv else load_librispeech(args.n)
    refs = [normalizer(r) for r in refs_raw]
    keep = [i for i, r in enumerate(refs) if r.strip()]
    audios, refs = [audios[i] for i in keep], [refs[i] for i in keep]
    minutes = sum(len(a) for a in audios) / SR / 60
    print(f"{len(refs)} clips, {minutes:.1f} minutes of audio. Models: {chosen}")

    results = {}
    for k in chosen:
        e = REGISTRY[k]
        print(f"\nRunning {k} ...")
        try:
            texts, sec = BACKENDS[e["backend"]](e, audios, lang, args.batch)
        except Exception as ex:
            print(f"  SKIPPED {k}: {type(ex).__name__}: {str(ex)[:200]}")
            cleanup()
            continue
        cleanup()
        hyps = [normalizer(t) for t in texts]
        errs, lens = word_errors(refs, hyps)
        results[k] = {"errs": errs, "lens": lens, "hyps": hyps,
                      "cer": jiwer.cer(refs, hyps), "rtfx": minutes * 60 / sec}
        print(f"  WER = {100 * errs.sum() / lens.sum():.2f}%   RTFx = {results[k]['rtfx']:.1f}")

    if BASELINE not in results:
        raise SystemExit("Baseline failed, so comparisons cannot be computed.")

    table = summarize(results, BASELINE)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}" if abs(x) < 0.01 else f"{x:.2f}")
    print("\n================ RESULTS (sorted by WER) ================")
    print(table.to_string(index=False))
    print("\np_holm < 0.05 = difference from baseline is statistically significant "
          "(corrected for comparing many models).")

    table.to_csv("asr_comparison_results.csv", index=False)
    detail = pd.DataFrame({"reference": refs})
    for k, r in results.items():
        detail[f"{k}_hyp"] = r["hyps"]
        detail[f"{k}_errors"] = r["errs"]
    detail.to_csv("asr_comparison_details.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table
    yerr = [t["WER_%"] - t["CI95_low_%"], t["CI95_high_%"] - t["WER_%"]]
    plt.figure(figsize=(9, 5))
    plt.bar(t["model"], t["WER_%"], yerr=yerr, capsize=5)
    plt.ylabel("WER % (lower is better)")
    plt.title(f"ASR comparison, language={lang} (95% bootstrap CI)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig("asr_comparison_chart.png", dpi=150)
    print("Saved: asr_comparison_results.csv, asr_comparison_details.csv, asr_comparison_chart.png")
    return table


if __name__ ==  "__main__":
    main()
