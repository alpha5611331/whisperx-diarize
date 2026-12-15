"""Local speech-to-text with speaker diarization (WhisperX + pyannote).

Writes <stem>.json (raw segments/words), <stem>.md (speaker turns) and <stem>.srt.
Re-render with different speaker names without re-running models via --from-json.
"""

import argparse
import gc
import warnings
import json
import os
from datetime import timedelta
from pathlib import Path

warnings.filterwarnings("ignore", message=".*torchcodec.*")

# Keep all downloaded models inside this project (models/ is gitignored).
# Must be set before huggingface_hub / torch are imported.
MODELS = Path(__file__).resolve().parent / "models"
os.environ.setdefault("HF_HUB_CACHE", str(MODELS / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

if os.name == "nt":
    # Creating symlinks on Windows needs admin rights or Developer Mode, and huggingface_hub's
    # detection can misjudge it (WinError 1314). Always copy into the cache instead.
    import huggingface_hub.file_download as _hf_fd

    _hf_fd.are_symlinks_supported = lambda *a, **k: False


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    p = Path.home() / ".cache" / "huggingface" / "token"
    return p.read_text().strip() if p.exists() else None


def free(*objs):
    import torch

    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def run(args) -> dict:
    import torch
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8")
    print(f"[device] {device} / {compute}")

    audio = whisperx.load_audio(str(args.audio))
    duration = len(audio) / 16000

    print("[1/3] transcribing ...")
    if args.batched:
        # Fast, but batched decoding can silently drop speech in dense 30 s chunks.
        asr_options = {"beam_size": args.beam_size}
        if args.prompt:
            asr_options["initial_prompt"] = args.prompt
        model = whisperx.load_model(
            args.model, device, compute_type=compute, language=args.language, asr_options=asr_options
        )
        result = model.transcribe(audio, batch_size=args.batch_size, language=args.language, print_progress=True)
    else:
        # Default: sequential faster-whisper decoding with Silero VAD. Slower, but complete,
        # and VAD stops hallucinated text in silent stretches.
        from faster_whisper import WhisperModel

        model = WhisperModel(args.model, device=device, compute_type=compute)
        segs, info = model.transcribe(
            audio,
            language=args.language,
            beam_size=args.beam_size,
            initial_prompt=args.prompt,
            hotwords=args.hotwords,
            # Conditioning on previous text causes style drift (lost casing/punctuation)
            # and repetition loops on long recordings.
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        result = {"segments": [], "language": info.language}
        for s in segs:
            result["segments"].append({"start": s.start, "end": s.end, "text": s.text.strip()})
            print(f"  {100 * s.end / duration:5.1f}%  [{s.start:7.1f}] {s.text.strip()[:70]}", flush=True)
    language = result["language"]
    free(model)

    print("[2/3] aligning ...")
    model_a, meta = whisperx.load_align_model(language_code=language, device=device)
    result = whisperx.align(result["segments"], model_a, meta, audio, device, return_char_alignments=False)
    free(model_a)

    print("[3/3] diarizing ...")
    diar = DiarizationPipeline(model_name=args.diar_model, token=hf_token(), device=device)
    kw = {}
    if args.speakers:
        kw["num_speakers"] = args.speakers
    else:
        if args.min_speakers:
            kw["min_speakers"] = args.min_speakers
        if args.max_speakers:
            kw["max_speakers"] = args.max_speakers
    turns = diar(audio, progress_callback=lambda p: print(f"diarization {p:.0f}%", flush=True), **kw)
    result = whisperx.assign_word_speakers(turns, result, fill_nearest=True)

    return {
        "source": args.audio.name,
        "language": language,
        "duration": duration,
        "model": args.model,
        "segments": [
            {
                "start": s.get("start"),
                "end": s.get("end"),
                "speaker": s.get("speaker"),
                "text": s.get("text", "").strip(),
                "words": s.get("words", []),
            }
            for s in result["segments"]
        ],
    }


def ts(sec: float, srt: bool = False) -> str:
    sec = max(0.0, sec or 0.0)
    if srt:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"
    t = int(sec)
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m:02}:{s:02}"


END = (".", "?", "!")


def smooth_boundaries(turns: list[dict], max_words: int = 3) -> list[dict]:
    """Fix speaker changes that land a word or two off, which happens when diarization and
    word timestamps disagree by a fraction of a second.

    - A turn that starts with a short fragment ending a sentence ("to you? So, ...") while the
      previous turn ends mid-sentence: the fragment goes back to the previous speaker.
    - A turn that ends with a short fragment after its last sentence end ("... rolling. Do")
      while the next turn starts lowercase: the fragment moves to the next speaker.
    """
    for i in range(1, len(turns)):
        prev, cur = turns[i - 1], turns[i]
        words = cur["text"].split()
        if prev["text"].rstrip().endswith(END):
            continue
        for n in range(1, min(max_words, len(words) - 1) + 1):
            if words[n - 1].endswith(END):
                prev["text"] += " " + " ".join(words[:n])
                cur["text"] = " ".join(words[n:])
                break
    for i in range(len(turns) - 1):
        cur, nxt = turns[i], turns[i + 1]
        words = cur["text"].split()
        nxt_first = nxt["text"].lstrip()[:1]
        if not nxt_first or not nxt_first.islower() or cur["text"].rstrip().endswith(END):
            continue
        for n in range(1, min(max_words, len(words) - 1) + 1):
            if words[-n - 1].endswith(END):
                nxt["text"] = " ".join(words[-n:]) + " " + nxt["text"]
                cur["text"] = " ".join(words[:-n])
                break
    merged = []
    for t in turns:
        if not t["text"].strip():
            continue
        if merged and merged[-1]["speaker"] == t["speaker"]:
            merged[-1]["text"] += " " + t["text"]
        else:
            merged.append(t)
    return merged


def render(data: dict, out: Path, names: dict[str, str], title: str | None):
    segs = data["segments"]
    label = lambda s: names.get(s.get("speaker") or "UNKNOWN", s.get("speaker") or "UNKNOWN")

    # Build turns from word-level speakers, so a speaker change inside a segment splits the turn.
    # Words without timing (e.g. some numbers) inherit the previous word's speaker.
    turns = []
    cur = None
    for s in segs:
        if not s["text"]:
            continue
        words = s.get("words") or [{"word": s["text"], "start": s["start"], "end": s["end"], "speaker": s.get("speaker")}]
        for w in words:
            spk = w.get("speaker") or (cur and cur["raw"]) or s.get("speaker") or "UNKNOWN"
            start = w.get("start", (cur or {}).get("end", s["start"]))
            end = w.get("end", start)
            if cur and cur["raw"] == spk:
                cur["text"] += " " + w["word"]
                cur["end"] = end
            else:
                cur = {"raw": spk, "speaker": names.get(spk, spk), "start": start, "end": end, "text": w["word"]}
                turns.append(cur)

    turns = smooth_boundaries(turns)
    speakers = sorted({t["speaker"] for t in turns})
    lines = [
        f"# {title or data['source']}",
        "",
        f"- Source: {data['source']}",
        f"- Duration: {ts(data['duration'])}",
        f"- Speakers: {', '.join(speakers)}",
        f"- Transcribed locally with WhisperX ({data['model']}) + pyannote diarization; may contain errors.",
        "",
        "---",
        "",
    ]
    for t in turns:
        lines += [f"**[{ts(t['start'])}] {t['speaker']}:** {t['text']}", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")

    srt = []
    for i, s in enumerate((s for s in segs if s["text"]), 1):
        srt += [str(i), f"{ts(s['start'], True)} --> {ts(s['end'], True)}", f"{label(s)}: {s['text']}", ""]
    out.with_suffix(".srt").write_text("\n".join(srt), encoding="utf-8")
    print(f"[done] {len(turns)} turns, speakers: {speakers}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path, help="audio/video file (anything ffmpeg reads)")
    ap.add_argument("-o", "--out", type=Path, help="output stem (default: next to the audio)")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--language", default=None, help="e.g. en; auto-detect if omitted")
    ap.add_argument("--prompt", help="initial prompt: names and domain terms to bias spelling")
    ap.add_argument("--hotwords", help="names/terms to boost in every window, e.g. 'Ryan, AppSheet, HIPAA'")
    ap.add_argument("--speakers",type=int, help="exact speaker count (most accurate if known)")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--names", help='relabel, e.g. "SPEAKER_00=Alice,SPEAKER_01=Bob"')
    ap.add_argument("--title", help="markdown heading")
    ap.add_argument("--from-json", action="store_true", help="re-render from <stem>.json without running models")
    ap.add_argument("--batched", action="store_true", help="faster batched decoding (may drop speech)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--compute-type", help="float16 (default on GPU), int8_float16, int8")
    ap.add_argument("--diar-model", default="pyannote/speaker-diarization-community-1")
    args = ap.parse_args()

    out = args.out or args.audio.with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    js = out.with_suffix(".json")
    if args.from_json:
        data = json.loads(js.read_text(encoding="utf-8"))
    else:
        data = run(args)
        js.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    names = dict(kv.split("=", 1) for kv in args.names.split(",")) if args.names else {}
    render(data, out, names, args.title)


if __name__ == "__main__":
    main()
