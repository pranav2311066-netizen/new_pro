"""
Test every model in the project and report which ones work on this computer.

Run inside the project folder (Windows):
    .venv\\Scripts\\python test_all_models.py                  # all models, English, 3 LibriSpeech clips
    .venv\\Scripts\\python test_all_models.py --defaults       # only the models marked default
    .venv\\Scripts\\python test_all_models.py --file my.mp4 --reference "the exact words spoken"
    .venv\\Scripts\\python test_all_models.py --file tamil.mp3 --language ta
    .venv\\Scripts\\python test_all_models.py --models whisper-tiny whisper-small mms-1b-all

For each model it prints OK or FAILED with the reason, plus speed and (if it has the
correct text) the word error rate. A summary table is saved to model_test_report.csv.

Note: the first test of each model downloads it. All models together are many GB.
"""
import argparse

import jiwer
import pandas as pd

print("Loading libraries (can take a minute)...", flush=True)
import compare_asr_models as cam


def explain(ex):
    """Turn an error into a short, helpful message."""
    text = f"{type(ex).__name__}: {str(ex)}"
    low = text.lower()
    if isinstance(ex, ModuleNotFoundError):
        return f"Missing library ({ex.name}). Run: python setup_and_run.py --reinstall"
    if "out of memory" in low or "defaultcpuallocator" in low:
        return "Not enough memory. Close other programs or test a smaller model."
    if "connection" in low or "timed out" in low or "offline" in low:
        return "Download failed. Check the internet connection and try again."
    if "trust_remote_code" in low:
        return "Model needs trust_remote_code. Check the model page on Hugging Face."
    return text[:250]


def load_test_audio(args):
    if args.file:
        audio = cam.load_audio_file(args.file)
        refs = [cam.normalizer(args.reference)] if args.reference else None
        return [audio], refs
    if args.language != "en":
        raise SystemExit("Without --file the test uses English LibriSpeech. "
                         "For another language give an audio file: --file clip.mp3 --language ta")
    audios, refs = cam.load_librispeech(args.n)
    return audios, [cam.normalizer(r) for r in refs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="audio or video file to test with")
    ap.add_argument("--reference", help="the correct text of that file (optional, enables WER)")
    ap.add_argument("--language", default="en")
    ap.add_argument("--n", type=int, default=3, help="number of LibriSpeech clips when no --file")
    ap.add_argument("--models", nargs="*", help="only test these models")
    ap.add_argument("--defaults", action="store_true", help="only test models marked default")
    args = ap.parse_args()

    audios, refs = load_test_audio(args)
    seconds = sum(len(a) for a in audios) / cam.SR
    print(f"Test audio: {len(audios)} clip(s), {seconds:.0f} seconds. Language: {args.language}\n")

    names = args.models or [k for k, v in cam.REGISTRY.items() if v["default"] or not args.defaults]
    report = []

    for name in names:
        entry = cam.REGISTRY.get(name)
        row = {"model": name, "status": "", "WER_%": None, "time_s": None, "RTFx": None,
               "sample": "", "note": ""}
        if entry is None:
            row.update(status="SKIPPED", note="Unknown model name")
        elif entry["langs"] != "*" and args.language not in entry["langs"]:
            row.update(status="SKIPPED", note=f"Does not support language '{args.language}'")
        else:
            print(f"Testing {name} ...", flush=True)
            try:
                texts, sec = cam.BACKENDS[entry["backend"]](entry, audios, args.language, 4)
                row.update(status="OK", time_s=round(sec, 1), RTFx=round(seconds / sec, 1),
                           sample=texts[0][:80])
                if refs:
                    hyps = [cam.normalizer(t) for t in texts]
                    row["WER_%"] = round(100 * jiwer.wer(refs, hyps), 2)
            except Exception as ex:
                row.update(status="FAILED", note=explain(ex))
            finally:
                cam.cleanup()
        report.append(row)
        line = f"  -> {row['status']}"
        if row["status"] == "OK":
            line += f"  time {row['time_s']}s  RTFx {row['RTFx']}"
            if row["WER_%"] is not None:
                line += f"  WER {row['WER_%']}%"
        elif row["note"]:
            line += f"  {row['note']}"
        print(line + "\n", flush=True)

    df = pd.DataFrame(report)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 70)
    print("=============== SUMMARY ===============")
    print(df[["model", "status", "WER_%", "time_s", "RTFx", "note"]].to_string(index=False))
    df.to_csv("model_test_report.csv", index=False)
    ok = (df["status"] == "OK").sum()
    print(f"\n{ok} of {len(df)} models worked. Saved: model_test_report.csv")


if __name__ == "__main__":
    main()
