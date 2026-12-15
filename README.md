# whisperx-diarize

Local speech-to-text with speaker diarization: [WhisperX](https://github.com/m-bain/whisperX) (Whisper large-v3 + word alignment) and pyannote `speaker-diarization-community-1`. Runs on the GPU (CUDA 12.8 torch, works on Blackwell).

```
uv sync
uv run whisperx_diarize.py meeting.m4a --language en --speakers 2 -o out/meeting
uv run whisperx_diarize.py meeting.m4a --prompt "Alice, Bob, Kubernetes, PostgreSQL" --speakers 2
uv run whisperx_diarize.py meeting.m4a -o out/meeting --from-json --names "SPEAKER_00=Alice,SPEAKER_01=Bob"
```

Writes `<stem>.json` (segments with word timestamps and speakers), `<stem>.md` (speaker turns with timestamps) and `<stem>.srt`.

- `--speakers N` sets the exact speaker count, which is the most accurate option when you know it. Otherwise use `--min-speakers` / `--max-speakers`.
- `--prompt` takes a sentence of context, and `--hotwords` takes names and jargon to boost in every window. Both improve spelling.
- By default decoding is sequential with VAD. That's complete and doesn't hallucinate in silence. `--batched` is faster but can drop speech in dense passages.
- Turns are split on word-level speaker changes, and boundaries that land a word or two off are smoothed.
- `--from-json` re-renders the outputs (for example to relabel speakers) without running the models again.

The diarization model is gated. Accept its terms at https://huggingface.co/pyannote/speaker-diarization-community-1, then log in with `hf auth login` or set `HF_TOKEN`. On the first run, Whisper large-v3, the wav2vec2 aligner and pyannote are downloaded into `models/` in this folder (about 3.5 GB). The folder is gitignored. Override the location with `HF_HUB_CACHE` / `TORCH_HOME`.
