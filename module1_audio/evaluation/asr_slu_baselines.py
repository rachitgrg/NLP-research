# evaluation/asr_slu_baselines.py
# ─────────────────────────────────────────────────────────────
# Module 1 – Task 3 speech baselines (C3, M3, M5, Reviewer Q5):
#   1. Per-speaker (S01/S02/S03) & noisy-room SNR sweep (clean, 15, 10, 5 dB)
#      for faster-whisper models (CPU & GPU).
#   2. IndicWhisper / fine-tuned Indian-language Whisper baseline
#      (e.g. vasista22/whisper-hindi-small) with Devanagari + Hinglish
#      bilingual object extraction (reusing module2's OBJECT_NAMES["hi"]).
#   3. Lightweight CPU-viable SLU baseline (frozen Whisper-tiny encoder +
#      Leave-One-Speaker-Out linear classifier) to test GPU-free operation.
#
# Usage (from module1_audio/):
#   ..\.venv\Scripts\python -B evaluation\asr_slu_baselines.py --download --out ..\research\reproduction_check\asr_baselines
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
MODULE_ROOT = EVAL_DIR.parent
PROJECT_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(MODULE_ROOT))

import speech.asr_config as asr_config  # noqa: E402
from evaluation.multilingual_benchmark import DEFAULT_MANIFEST, load_normalizer, object_correct, parse_backend  # noqa: E402
from speech.whisper_stt import WHISPER_SAMPLE_RATE, load_audio  # noqa: E402

OUT_DIR = PROJECT_ROOT / "research" / "experiments" / "2026-12-11_asr_slu_baselines"
PHRASES_PATH = PROJECT_ROOT / "module2_vision" / "guidance" / "phrases.py"

# Extra Devanagari spelling / plural variants beyond OBJECT_NAMES["hi"]
_EXTRA_HI_LEXICON: dict[str, str] = {
    "फोन": "cell phone", "मोबाइल": "cell phone", "सेलफोन": "cell phone",
    "बॉटल": "bottle", "बोतलें": "bottle",
    "किताबें": "book", "बुक": "book",
    "चाबियाँ": "keys", "चाबियां": "keys", "चाभियां": "keys",
    "चप्पलें": "slippers", "सैंडल": "slippers",
    "दवा": "medicine", "दवाइयाँ": "medicine", "दवाइयां": "medicine", "गोली": "medicine",
    "बटुआ": "wallet", "वॉलेट": "wallet",
    "मेज": "dining table", "टेबल": "dining table",
    "घडी": "watch", "वॉच": "watch",
    "चश्में": "glasses", "चश्मे": "glasses", "ग्लासेस": "glasses",
    "चार्ज़र": "charger",
    "लैपटॉप": "laptop", "कम्प्यूटर": "laptop",
    "कुर्सियाँ": "chair", "कुर्सियां": "chair",
    "अम्ब्रेला": "umbrella",
}


def load_bilingual_lexicon() -> dict[str, str]:
    """Build Devanagari word -> canonical target noun map from module2 phrases.py + variants."""
    spec = importlib.util.spec_from_file_location("m2_phrases", PHRASES_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lex = {v.strip(): k for k, v in mod.OBJECT_NAMES.get("hi", {}).items()}
    lex.update(_EXTRA_HI_LEXICON)
    return lex


def extract_bilingual_target(text: str, nlp, normalize, hi_lexicon: dict[str, str]) -> str:
    """Extract target noun from English, Hinglish, or Devanagari Hindi transcript."""
    if not text or not text.strip():
        return ""
    for tok in sorted(hi_lexicon, key=len, reverse=True):
        if tok in text:
            return normalize(hi_lexicon[tok])
    from nlp.query_parser import parse_query

    pred = parse_query(nlp, text).get("object") or ""
    return normalize(pred) if pred else ""


def add_indoor_noise(audio: np.ndarray, snr_db: float | None, seed: int = 0) -> np.ndarray:
    """Mix synthetic pink + 50Hz indoor hum noise into mono float32 audio at a target SNR (dB)."""
    if snr_db is None:
        return audio
    rng = np.random.default_rng(seed)
    n = len(audio)
    if n == 0:
        return audio
    # Pink-ish noise via 1/sqrt(f) spectral shaping + slight 50 Hz room hum
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / WHISPER_SAMPLE_RATE)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    t = np.arange(n, dtype=np.float32) / WHISPER_SAMPLE_RATE
    noise = pink / (np.std(pink) + 1e-8) + 0.15 * np.sin(2 * np.pi * 50.0 * t)
    # Measure active speech RMS (top 50% energy frames) so leading silence does not skew SNR
    sq = audio ** 2
    thresh = np.percentile(sq, 50)
    speech_rms = float(np.sqrt(np.mean(sq[sq >= thresh]) + 1e-10))
    noise_rms = float(np.sqrt(np.mean(noise ** 2) + 1e-10))
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    return (audio + noise * (target_noise_rms / noise_rms)).astype(np.float32)


def _set_online(download: bool) -> None:
    if not download:
        return
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(k, None)


def eval_faster_whisper_conditions(clips: list[dict], backend_specs: list[str], snrs: list[float | None],
                                   device: str | None, local_only: bool, nlp, normalize, hi_lex: dict[str, str]) -> list[dict]:
    from speech.transcriber_factory import create_transcriber

    rows = []
    for spec in backend_specs:
        b = parse_backend(spec)
        langs = sorted({c["language"] for c in clips}) if b["hint"] else [None]
        for lang in langs:
            tr = create_transcriber("whisper", local_files_only=local_only,
                                    model_size=b["model_size"], language=lang or "auto", device=device)
            todo = [c for c in clips if lang is None or c["language"] == lang]
            for snr in snrs:
                cond_name = "clean" if snr is None else f"snr{int(snr)}db"
                for i, c in enumerate(todo):
                    audio_path = _resolve_clip_path(c["audio_file"])
                    wav = add_indoor_noise(load_audio(str(audio_path)), snr, seed=i)
                    t0 = time.perf_counter()
                    text, det_lang, pred, err = "", "", "", ""
                    try:
                        segs, info = tr._model.transcribe(wav, beam_size=tr.beam_size, task="translate",
                                                          language=tr.language, vad_filter=True,
                                                          vad_parameters=dict(min_silence_duration_ms=300))
                        text = " ".join(s.text.strip() for s in segs).strip()
                        det_lang = tr.language or getattr(info, "language", "") or ""
                        pred = extract_bilingual_target(text, nlp, normalize, hi_lex)
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    lat = time.perf_counter() - t0
                    rows.append({
                        "backend": b["name"], "device": tr.device, "condition": cond_name,
                        "language": c["language"], "speaker": c.get("speaker", ""),
                        "audio_file": c["audio_file"], "gold": c["object"], "predicted": pred,
                        "detected_language": det_lang, "correct": object_correct(pred, c["object"], normalize),
                        "latency_s": lat, "text": text, "error": err,
                    })
            del tr
    return rows


def eval_hf_indic_whisper(clips: list[dict], model_id: str, snrs: list[float | None], device: str,
                          local_only: bool, nlp, normalize, hi_lex: dict[str, str]) -> list[dict]:
    """Evaluate a Hugging Face IndicWhisper / Hindi Whisper model (task=transcribe)."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype,
                                                      local_files_only=local_only).to(device).eval()
    if getattr(model.generation_config, "lang_to_id", None):
        gen_kwargs = {"language": "hi", "task": "transcribe"}
    else:
        model.config.forced_decoder_ids = None
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.forced_decoder_ids = None
        gen_kwargs = {"forced_decoder_ids": processor.get_decoder_prompt_ids(language="hi", task="transcribe")}
    rows = []
    hi_clips = [c for c in clips if c["language"] == "hi"]
    for snr in snrs:
        cond_name = "clean" if snr is None else f"snr{int(snr)}db"
        for i, c in enumerate(hi_clips):
            wav = add_indoor_noise(load_audio(str(_resolve_clip_path(c["audio_file"]))), snr, seed=i)
            inp = processor.feature_extractor(wav, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="pt")
            feats = inp.input_features.to(device=device, dtype=dtype)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                gen_ids = model.generate(feats, max_new_tokens=64, **gen_kwargs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            lat = time.perf_counter() - t0
            text = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            pred = extract_bilingual_target(text, nlp, normalize, hi_lex)
            rows.append({
                "backend": f"hf:{model_id.split('/')[-1]}", "device": device, "condition": cond_name,
                "language": "hi", "speaker": c.get("speaker", ""), "audio_file": c["audio_file"],
                "gold": c["object"], "predicted": pred, "detected_language": "hi",
                "correct": object_correct(pred, c["object"], normalize),
                "latency_s": lat, "text": text, "error": "",
            })
    return rows


def eval_lightweight_cpu_slu(clips: list[dict], encoder_id: str, snrs: list[float | None],
                             local_only: bool, normalize) -> list[dict]:
    """Leave-One-Speaker-Out linear SLU head on frozen Whisper-tiny encoder (CPU-only latency test)."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoProcessor, WhisperModel

    processor = AutoProcessor.from_pretrained(encoder_id, local_files_only=local_only)
    enc = WhisperModel.from_pretrained(encoder_id, local_files_only=local_only).get_encoder().to("cpu").eval()

    def encode_clip(wav: np.ndarray) -> tuple[np.ndarray, float]:
        inp = processor.feature_extractor(wav, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            h = enc(inp.input_features).last_hidden_state.mean(dim=1)[0].numpy()
        return h, time.perf_counter() - t0

    # Canonical single label per prompt (first gold alias normalized)
    labels = [normalize(c["object"].split("|")[0]) for c in clips]
    speakers = sorted({c.get("speaker", "") for c in clips})
    clean_embs = np.stack([encode_clip(load_audio(str(_resolve_clip_path(c["audio_file"]))))[0] for c in clips])

    rows = []
    for snr in snrs:
        cond_name = "clean" if snr is None else f"snr{int(snr)}db"
        if snr is None:
            embs = clean_embs
            lats = [encode_clip(load_audio(str(_resolve_clip_path(c["audio_file"]))))[1] for c in clips]
        else:
            pairs = [encode_clip(add_indoor_noise(load_audio(str(_resolve_clip_path(c["audio_file"]))), snr, seed=i))
                     for i, c in enumerate(clips)]
            embs = np.stack([p[0] for p in pairs])
            lats = [p[1] for p in pairs]
        for spk in speakers:
            tr_idx = [i for i, c in enumerate(clips) if c.get("speaker", "") != spk]
            te_idx = [i for i, c in enumerate(clips) if c.get("speaker", "") == spk]
            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(clean_embs[tr_idx], [labels[i] for i in tr_idx])
            t_cls = time.perf_counter()
            preds = clf.predict(embs[te_idx])
            cls_per_clip = (time.perf_counter() - t_cls) / max(1, len(te_idx))
            for idx, pred in zip(te_idx, preds):
                c = clips[idx]
                rows.append({
                    "backend": f"slu_loso:{encoder_id.split('/')[-1]}", "device": "cpu", "condition": cond_name,
                    "language": c["language"], "speaker": spk, "audio_file": c["audio_file"],
                    "gold": c["object"], "predicted": pred, "detected_language": c["language"],
                    "correct": object_correct(pred, c["object"], normalize),
                    "latency_s": lats[idx] + cls_per_clip, "text": f"[SLU->{pred}]", "error": "",
                })
    return rows


def _resolve_clip_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_file():
        return p
    if (EVAL_DIR / rel).is_file():
        return EVAL_DIR / rel
    return DEFAULT_MANIFEST.parent / rel


def summarise_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        for spk in (r["speaker"], "all"):
            for lang in (r["language"], "all"):
                groups[(r["backend"], r["condition"], lang, spk)].append(r)
    out = []
    for (backend, cond, lang, spk), items in sorted(groups.items()):
        lats = [float(r["latency_s"]) for r in items if not r["error"]]
        out.append({
            "backend": backend, "condition": cond, "language": lang, "speaker": spk,
            "n": len(items),
            "object_accuracy": round(sum(bool(r["correct"]) for r in items) / len(items), 4),
            "median_latency_s": round(statistics.median(lats), 4) if lats else None,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Task 3 speech baselines (IndicWhisper, noisy SNR, per-speaker, CPU SLU).")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--fw-backends", nargs="*", default=["whisper:small+hint", "whisper:large-v3", "whisper:large-v3+hint"])
    ap.add_argument("--hf-asr", nargs="*", default=["vasista22/whisper-hindi-small"])
    ap.add_argument("--slu-encoder", default="openai/whisper-tiny")
    ap.add_argument("--snrs", nargs="*", type=float, default=[15.0, 10.0, 5.0])
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    _set_online(args.download)
    local_only = not args.download

    with open(args.manifest, encoding="utf-8") as f:
        clips = list(csv.DictReader(f))

    from nlp.keyword_extractor import load_nlp_model

    nlp = load_nlp_model("en_core_web_sm")
    normalize = load_normalizer()
    hi_lex = load_bilingual_lexicon()
    snr_list: list[float | None] = [None] + list(args.snrs)

    all_rows: list[dict] = []
    if args.fw_backends:
        print("=== Faster-Whisper (clean + noisy SNR + per-speaker) ===", flush=True)
        all_rows += eval_faster_whisper_conditions(clips, args.fw_backends, snr_list, args.device, local_only, nlp, normalize, hi_lex)
    for hf_id in args.hf_asr:
        print(f"=== IndicWhisper / HF Hindi ASR ({hf_id}) ===", flush=True)
        all_rows += eval_hf_indic_whisper(clips, hf_id, snr_list, args.device, local_only, nlp, normalize, hi_lex)
    if args.slu_encoder:
        print(f"=== Lightweight CPU-only SLU (LOSO: {args.slu_encoder}) ===", flush=True)
        all_rows += eval_lightweight_cpu_slu(clips, args.slu_encoder, snr_list, local_only, normalize)

    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_p = args.out / f"asr_slu_baselines_{stamp}.csv"
    sum_p = args.out / f"asr_slu_summary_{stamp}.csv"
    md_p = args.out / f"asr_slu_summary_{stamp}.md"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    summary = summarise_rows(all_rows)
    with open(sum_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    lines = [f"# Task 3 ASR / SLU & Noise Baselines ({stamp})", "",
             "| Backend | Condition | Lang | Speaker | n | Object Acc | Median Lat (s) |",
             "|---|---|---|---|---:|---:|---:|"]
    for r in summary:
        if r["speaker"] == "all" or r["condition"] == "clean":
            lat_s = f"{r['median_latency_s']:.3f}" if r["median_latency_s"] is not None else "—"
            lines.append(f"| {r['backend']} | {r['condition']} | {r['language']} | {r['speaker']} | "
                         f"{r['n']} | {r['object_accuracy']:.1%} | {lat_s} |")
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_p}\nwrote {md_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
