"""
FastAPI service and lightweight web UI for Module 8 (audio/video transcription).

Endpoints:
- GET /           : Web UI for uploading media and viewing transcripts.
- POST /api/transcribe : Accepts audio/video upload, returns timestamps + optional summary.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import google.generativeai as genai
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from llama_cpp import Llama
from pywhispercpp.model import Model

from config import (
    MODEL_PATH,
    WHISPER_MODEL_PATH,
    WHISPER_PARAMS,
    check_model_exists,
    check_whisper_model_exists,
)


app = FastAPI(title="Module 8 Transcription API", version="1.0")


AUDIO_SUFFIXES = {".wav", ".mp3"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}

_whisper_model: Optional[Model] = None
_llm: Optional[Llama] = None
_gemini_model: Optional[genai.GenerativeModel] = None

# Hardcoded Gemini API key per request; environment variable GEMINI_API_KEY can override.
GEMINI_KEY_FALLBACK = "AIzaSyB_ZtgTNIaywzAVtdKOpjAmxwZRqKGbrxs"


def _ensure_models_loaded() -> Tuple[Model, Llama]:
    """Lazily load Whisper + Llama models once for the process."""
    global _whisper_model, _llm

    if _whisper_model is None:
        check_whisper_model_exists()
        _whisper_model = Model(
            str(WHISPER_MODEL_PATH),
            n_threads=WHISPER_PARAMS["n_threads"],
        )

    if _llm is None:
        check_model_exists()
        _llm = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=30000,
            n_gpu_layers=0,
            verbose=False,
        )

    return _whisper_model, _llm


def _get_gemini_model() -> genai.GenerativeModel:
    """Configure and return a Gemini model if the API key is present."""
    global _gemini_model
    if _gemini_model is not None:
        return _gemini_model

    api_key = os.getenv("GEMINI_API_KEY") or GEMINI_KEY_FALLBACK

    # Configure client with API key; rely on default API version for current SDK.
    genai.configure(api_key=api_key)
    _gemini_model = genai.GenerativeModel("gemini-2.5-flash")
    return _gemini_model


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.mmm format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    milliseconds = int((secs % 1) * 1000)
    secs = int(secs)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def _extract_audio_from_video(video_path: Path) -> Optional[Path]:
    """Extract audio from video file using ffmpeg."""
    temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_audio_path = Path(temp_audio.name)
    temp_audio.close()

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-y",
                str(temp_audio_path),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return temp_audio_path
        temp_audio_path.unlink(missing_ok=True)
        return None
    except Exception:
        temp_audio_path.unlink(missing_ok=True)
        return None


def _transcribe_with_timestamps(audio_path: Path, whisper_model: Model):
    """Transcribe audio file with word-level timestamps."""
    segments = whisper_model.transcribe(
        str(audio_path),
        n_threads=WHISPER_PARAMS["n_threads"],
    )

    transcript_segments: List[dict] = []
    full_text: List[str] = []

    for segment in segments:
        start_time = _format_timestamp(segment.t0 / 100.0)
        end_time = _format_timestamp(segment.t1 / 100.0)
        text = segment.text.strip()

        if text:
            transcript_segments.append(
                {"start": start_time, "end": end_time, "text": text}
            )
            full_text.append(text)

    return transcript_segments, " ".join(full_text)


def _generate_summary(llm: Llama, transcript_text: str) -> str:
    """Generate a concise summary of the transcript using the LLM."""
    prompt = f"""You are a legal-aware summarization system.
Your goal is to convert raw legal text into a clean, structured outline of the key components.

Instructions:

Summarize the following legal text into clear, logical sections.
Your summary should:

Identify the high-level components (e.g., Background, Issues, Arguments, Evidence, Ruling, Orders, Key Dates, Parties, Procedural Posture).

Condense the material while retaining legal significance and accuracy.

Use bullet points and section headers for clarity.

Avoid legal jargon when possible—make it easy to understand for non-attorneys.

Preserve important facts, deadlines, motions filed, and decisions.

Transcript:
{transcript_text}

Summary:"""

    response = llm.create_completion(
        prompt=prompt,
        max_tokens=512,  # allow longer summaries to avoid truncation
        temperature=0.7,
    )
    usage = response.get("usage", {}) if isinstance(response, dict) else {}
    summary_text = response["choices"][0]["text"].strip()
    return summary_text, {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }


def _generate_gemini_summary(
    model: genai.GenerativeModel, transcript_text: str
) -> Tuple[str, dict]:
    """Generate a summary via Gemini with token usage."""
    prompt = f"""You are a legal-aware summarization system.
Your goal is to convert raw legal text into a clean, structured outline of the key components.

Instructions:

Summarize the following legal text into clear, logical sections.
Your summary should:

Identify the high-level components (e.g., Background, Issues, Arguments, Evidence, Ruling, Orders, Key Dates, Parties, Procedural Posture).

Condense the material while retaining legal significance and accuracy.

Use bullet points and section headers for clarity.

Avoid legal jargon when possible—make it easy to understand for non-attorneys.

Preserve important facts, deadlines, motions filed, and decisions.

Transcript:
{transcript_text}

Summary:"""
    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0.7, "max_output_tokens": 512},
    )
    usage = getattr(response, "usage_metadata", {}) or {}
    return (
        (response.text or "").strip(),
        {
            "prompt_tokens": usage.get("prompt_token_count", 0),
            "completion_tokens": usage.get("candidates_token_count", 0),
            "total_tokens": usage.get("total_token_count", 0),
        },
    )


def _persist_upload(upload: UploadFile) -> Path:
    """Write UploadFile contents to a temporary file and return its path."""
    suffix = Path(upload.filename or "").suffix or ".bin"
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    with temp_file as tmp:
        shutil.copyfileobj(upload.file, tmp)
    return Path(temp_file.name)


def _build_response_payload(
    file_name: str,
    file_type: str,
    segments: List[dict],
    summary_local: Optional[str],
    summary_gemini: Optional[str],
    llm_usage: Optional[dict],
    gemini_usage: Optional[dict],
):
    total_duration = segments[-1]["end"] if segments else "00:00:00.000"
    full_text = " ".join([s["text"] for s in segments])
    return {
        "file_name": file_name,
        "file_type": file_type,
        "summary": summary_local,  # backward compatibility
        "summary_local": summary_local,
        "summary_gemini": summary_gemini,
        "segments": segments,
        "stats": {
            "duration": total_duration,
            "total_segments": len(segments),
            "total_words": len(full_text.split()),
            "total_characters": len(full_text),
        },
        "usage": {
            "llm_local": llm_usage,
            "gemini": gemini_usage,
        },
    }


async def _run_transcription(
    upload: UploadFile, summary: bool
) -> JSONResponse:
    """Process upload end-to-end: save, transcribe, summarize, clean up."""
    temp_media_path: Optional[Path] = None
    temp_audio_path: Optional[Path] = None

    try:
        temp_media_path = _persist_upload(upload)
        suffix = temp_media_path.suffix.lower()
        is_video = suffix in VIDEO_SUFFIXES
        is_audio = suffix in AUDIO_SUFFIXES

        if not (is_audio or is_video):
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Upload wav, mp3, mp4, mov, avi, or mkv.",
            )

        whisper_model, llm = _ensure_models_loaded()

        if is_video:
            temp_audio_path = _extract_audio_from_video(temp_media_path)
            if temp_audio_path is None:
                raise HTTPException(
                    status_code=500,
                    detail="Failed to extract audio from video. Check ffmpeg availability.",
                )
            audio_path = temp_audio_path
        else:
            audio_path = temp_media_path

        segments, full_text = await run_in_threadpool(
            _transcribe_with_timestamps, audio_path, whisper_model
        )

        summary_text: Optional[str] = None
        llm_usage: Optional[dict] = None
        gemini_text: Optional[str] = None
        gemini_usage: Optional[dict] = None
        if summary and full_text:
            summary_text, llm_usage = await run_in_threadpool(
                _generate_summary, llm, full_text
            )
            try:
                gemini_model = _get_gemini_model()
                gemini_text, gemini_usage = await run_in_threadpool(
                    _generate_gemini_summary, gemini_model, full_text
                )
            except HTTPException:
                # Bubble API key/config errors so the caller sees them.
                raise
            except Exception as exc:  # keep local summary even if Gemini fails
                gemini_text = f"Gemini summary unavailable: {exc}"

        payload = _build_response_payload(
            file_name=upload.filename or audio_path.name,
            file_type="Video" if is_video else "Audio",
            segments=segments,
            summary_local=summary_text,
            summary_gemini=gemini_text,
            llm_usage=llm_usage,
            gemini_usage=gemini_usage,
        )
        return JSONResponse(payload)
    finally:
        if temp_media_path and temp_media_path.exists():
            temp_media_path.unlink()
        if temp_audio_path and temp_audio_path.exists():
            temp_audio_path.unlink()


@app.post("/api/transcribe")
async def transcribe_media(
    file: UploadFile = File(...),
    summary: bool = Form(True),
):
    """Upload audio/video and receive timestamped transcript + optional summary."""
    try:
        return await _run_transcription(file, summary)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Transcription failed: {exc}"
        ) from exc


@app.get("/", response_class=HTMLResponse)
async def web_ui():
    """Serve a lightweight single-page UI for uploading media."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Legal Evidence Summarizer</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #0b1221;
      --panel: #101a30;
      --accent: #6ce5b2;
      --accent-2: #7ea9ff;
      --text: #e7ecf5;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Menlo", "SFMono-Regular", "Fira Mono", "JetBrains Mono", monospace;
      background: radial-gradient(circle at 15% 20%, rgba(124, 191, 255, 0.14), transparent 40%), radial-gradient(circle at 80% 0%, rgba(108, 229, 178, 0.2), transparent 35%), var(--bg);
      color: var(--text);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px 16px;
    }
    .shell {
      width: min(1100px, 100%);
      background: linear-gradient(135deg, rgba(16,26,48,0.92), rgba(13,19,33,0.94));
      border: 1px solid rgba(255,255,255,0.06);
      border-radius: 18px;
      box-shadow: 0 20px 70px rgba(0,0,0,0.45);
      padding: 28px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 16px;
    }
    h1 {
      margin: 0;
      font-size: 24px;
      letter-spacing: 0.6px;
    }
    .badge {
      padding: 6px 10px;
      border-radius: 8px;
      background: rgba(108, 229, 178, 0.12);
      color: var(--accent);
      border: 1px solid rgba(108,229,178,0.35);
      font-size: 12px;
    }
    form {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      padding: 18px;
      background: var(--panel);
      border-radius: 12px;
      border: 1px solid rgba(255,255,255,0.05);
      margin-bottom: 18px;
      align-items: center;
    }
    .controls {
      display: flex;
      gap: 12px;
      align-items: center;
      flex: 0 0 auto;
    }
    .toggle {
      display: flex;
      gap: 8px;
      align-items: center;
      color: var(--muted);
      font-size: 14px;
    }
    input[type="file"] {
      flex: 1 1 260px;
      padding: 10px;
      border: 1px dashed rgba(255,255,255,0.2);
      border-radius: 10px;
      background: rgba(255,255,255,0.02);
      color: var(--muted);
    }
    button {
      border: none;
      background: linear-gradient(120deg, var(--accent), var(--accent-2));
      color: #0b1221;
      font-weight: 700;
      letter-spacing: 0.5px;
      padding: 12px 14px;
      border-radius: 12px;
      cursor: pointer;
      transition: transform 120ms ease, box-shadow 120ms ease;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 10px 25px rgba(124,191,255,0.18); }
    button:disabled { opacity: 0.6; cursor: not-allowed; transform: none; box-shadow: none; }
    .status {
      min-height: 26px;
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 8px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 14px;
    }
    .grid.summaries { margin-top: 14px; }
    .panel {
      background: var(--panel);
      border-radius: 12px;
      padding: 14px;
      border: 1px solid rgba(255,255,255,0.05);
      min-height: 120px;
    }
    .panel h2 {
      margin: 0 0 8px;
      font-size: 16px;
      color: var(--accent);
    }
    .transcript {
      max-height: 380px;
      overflow: auto;
      border-radius: 10px;
      border: 1px solid rgba(255,255,255,0.05);
      background: rgba(0,0,0,0.15);
      padding: 10px;
      line-height: 1.4;
      font-size: 14px;
    }
    .segment {
      padding: 8px 10px;
      border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .timestamp { color: var(--accent-2); margin-right: 6px; font-weight: 700; }
    .summary { color: var(--text); }
    @media (max-width: 720px) {
      form { flex-direction: column; align-items: stretch; }
      input[type="file"] { width: 100%; }
      button { width: 100%; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <h1>Legal Evidence Summarizer</h1>
      <span class="badge">FastAPI · Whisper.cpp · Llama.cpp</span>
    </header>
    <form id="upload-form">
      <input id="file-input" type="file" accept=".wav,.mp3,.mp4,.mov,.avi,.mkv" required />
      <div class="controls">
        <label class="toggle">
          <input id="summary-toggle" type="checkbox" checked />
          <span>Generate summary</span>
        </label>
        <button type="submit">Transcribe</button>
      </div>
    </form>
    <div class="status" id="status">Upload an audio or video file to begin.</div>
    <div class="panel">
      <h2>Stats</h2>
      <div id="stats" class="summary">—</div>
    </div>
    <div class="grid summaries">
      <div class="panel">
        <h2>Local Summary</h2>
        <div id="summary-local" class="summary">—</div>
      </div>
      <div class="panel">
        <h2>Gemini Summary</h2>
        <div id="summary-gemini" class="summary">—</div>
      </div>
    </div>
    <div class="panel" style="margin-top:14px;">
      <h2>Transcript</h2>
      <div id="transcript" class="transcript">—</div>
    </div>
  </div>

  <script>
    const form = document.getElementById('upload-form');
    const fileInput = document.getElementById('file-input');
    const summaryToggle = document.getElementById('summary-toggle');
    const statusEl = document.getElementById('status');
    const summaryLocalEl = document.getElementById('summary-local');
    const summaryGeminiEl = document.getElementById('summary-gemini');
    const statsEl = document.getElementById('stats');
    const transcriptEl = document.getElementById('transcript');

    const renderMarkdown = (text, el) => {
      if (!text) {
        el.textContent = '—';
        return;
      }
      if (window.marked && typeof window.marked.parse === 'function') {
        el.innerHTML = window.marked.parse(text);
      } else {
        el.textContent = text;
      }
    };

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const file = fileInput.files[0];
      if (!file) {
        statusEl.textContent = 'Please choose a media file first.';
        return;
      }

      const data = new FormData();
      data.append('file', file);
      data.append('summary', summaryToggle.checked);

      statusEl.textContent = 'Processing… this can take a bit for large files.';
      summaryLocalEl.textContent = '—';
      summaryGeminiEl.textContent = '—';
      statsEl.textContent = '—';
      transcriptEl.textContent = '—';

      try {
        const res = await fetch('/api/transcribe', {
          method: 'POST',
          body: data,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || 'Request failed');
        }
        const payload = await res.json();
        statusEl.textContent = `Done: ${payload.file_name} (${payload.file_type})`;
        renderMarkdown(payload.summary_local || 'Summary disabled.', summaryLocalEl);
        renderMarkdown(payload.summary_gemini || 'Gemini summary unavailable (check key).', summaryGeminiEl);

        const usageLocal = payload.usage && payload.usage.llm_local;
        const usageGemini = payload.usage && payload.usage.gemini;
        const tokensLocal = usageLocal
          ? `Local LLM: ${usageLocal.total_tokens} tokens (prompt ${usageLocal.prompt_tokens}, completion ${usageLocal.completion_tokens})`
          : 'Local LLM: —';
        const tokensGemini = usageGemini
          ? `Gemini: ${usageGemini.total_tokens} tokens (prompt ${usageGemini.prompt_tokens}, completion ${usageGemini.completion_tokens})`
          : 'Gemini: —';
        statsEl.innerHTML = `
          <div>Duration ${payload.stats.duration} · ${payload.stats.total_segments} segments · ${payload.stats.total_words} words</div>
          <div>${tokensLocal}</div>
          <div>${tokensGemini}</div>
        `;

        if (payload.segments.length === 0) {
          transcriptEl.textContent = 'No transcript returned.';
        } else {
          transcriptEl.innerHTML = payload.segments.map(seg => (
            `<div class="segment"><span class="timestamp">[${seg.start} → ${seg.end}]</span>${seg.text}</div>`
          )).join('');
        }
      } catch (err) {
        statusEl.textContent = err.message || 'Unexpected error';
        summaryEl.textContent = '—';
        statsEl.textContent = '—';
        transcriptEl.textContent = '—';
      }
    });
  </script>
</body>
</html>
"""
