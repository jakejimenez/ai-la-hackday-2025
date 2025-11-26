"""
Module 8: Audio Transcription with Timestamps
Learn: Audio transcription with word-level timestamps and AI-generated summaries
Supports both audio (.wav, .mp3) and video (.mp4, .mov, .avi, .mkv) files
"""

import subprocess
import tempfile
from pathlib import Path
from pywhispercpp.model import Model
from llama_cpp import Llama
from config import (
    WHISPER_MODEL_PATH,
    WHISPER_PARAMS,
    MODEL_PATH,
    check_whisper_model_exists,
    check_model_exists,
    print_section,
)


def extract_audio_from_video(video_path):
    """
    Extract audio from video file using ffmpeg

    Args:
        video_path: Path to video file

    Returns:
        Path to temporary audio file, or None if extraction fails
    """
    print(f"🎬 Extracting audio from video: {video_path.name}")

    # Create a temporary file for the audio
    temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_audio_path = Path(temp_audio.name)
    temp_audio.close()

    try:
        # Use ffmpeg to extract audio
        result = subprocess.run([
            'ffmpeg',
            '-i', str(video_path),
            '-vn',  # No video
            '-acodec', 'pcm_s16le',  # PCM 16-bit
            '-ar', '16000',  # 16kHz sample rate (Whisper's native rate)
            '-ac', '1',  # Mono
            '-y',  # Overwrite output file
            str(temp_audio_path)
        ], capture_output=True, text=True)

        if result.returncode == 0:
            print("✅ Audio extracted successfully")
            return temp_audio_path
        else:
            print(f"❌ Failed to extract audio: {result.stderr}")
            temp_audio_path.unlink(missing_ok=True)
            return None

    except Exception as e:
        print(f"❌ Error extracting audio: {e}")
        temp_audio_path.unlink(missing_ok=True)
        return None


def format_timestamp(seconds):
    """
    Convert seconds to HH:MM:SS.mmm format

    Args:
        seconds: Time in seconds (can be float)

    Returns:
        Formatted timestamp string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    milliseconds = int((secs % 1) * 1000)
    secs = int(secs)

    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def transcribe_with_timestamps(audio_path, whisper_model):
    """
    Transcribe audio file with word-level timestamps

    Args:
        audio_path: Path to audio file
        whisper_model: Loaded Whisper model instance

    Returns:
        List of transcript segments with timestamps
    """
    print(f"\n🎤 Transcribing: {audio_path.name}")
    print("⏳ This may take a moment...\n")

    # Transcribe the audio
    segments = whisper_model.transcribe(
        str(audio_path),
        n_threads=WHISPER_PARAMS["n_threads"]
    )

    # Collect timestamped segments
    transcript_segments = []
    full_text = []

    for segment in segments:
        start_time = format_timestamp(segment.t0 / 100.0)
        end_time = format_timestamp(segment.t1 / 100.0)
        text = segment.text.strip()

        if text:  # Only include non-empty segments
            transcript_segments.append({
                "start": start_time,
                "end": end_time,
                "text": text
            })
            full_text.append(text)

    return transcript_segments, " ".join(full_text)


def generate_summary(llm, transcript_text):
    """
    Generate a concise summary of the transcript using the LLM

    Args:
        llm: Loaded Llama model instance
        transcript_text: Full transcript text

    Returns:
        Generated summary text
    """
    print("\n🤖 Generating AI summary...")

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
        max_tokens=512,
        temperature=0.7,
        stop=["Transcript:", "\n\n\n"]
    )

    summary = response['choices'][0]['text'].strip()
    return summary


def display_transcript(segments):
    """
    Display the transcript with timestamps in a formatted way

    Args:
        segments: List of transcript segments with timestamps
    """
    print_section("Timestamped Transcript")

    for segment in segments:
        timestamp = f"[{segment['start']} --> {segment['end']}]"
        print(f"{timestamp:30} {segment['text']}")


def main():
    print("=== Module 8: Audio/Video Transcription with Timestamps ===\n")

    # Check if models exist
    check_whisper_model_exists()
    check_model_exists()

    # Load Whisper model for transcription
    print("\n📥 Loading Whisper model for transcription...")
    whisper_model = Model(
        str(WHISPER_MODEL_PATH),
        n_threads=WHISPER_PARAMS["n_threads"]
    )
    print("✅ Whisper model loaded")

    # Load LLM for summary generation
    print("\n📥 Loading LLM for summary generation...")
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=30000,
        n_gpu_layers=0,
        verbose=False
    )
    print("✅ LLM loaded")

    # Find audio or video files to transcribe
    samples_dir = Path("samples")
    audio_files = (
        list(samples_dir.glob("*.wav")) +
        list(samples_dir.glob("*.mp3"))
    )
    video_files = (
        list(samples_dir.glob("*.mp4")) +
        list(samples_dir.glob("*.mov")) +
        list(samples_dir.glob("*.avi")) +
        list(samples_dir.glob("*.mkv"))
    )

    all_files = audio_files + video_files

    if not all_files:
        print("\n❌ No audio or video files found in samples/ directory")
        print("   Please add audio (.wav, .mp3) or video (.mp4, .mov, .avi, .mkv) files")
        return

    # Use the first file found
    file_path = all_files[0]
    temp_audio_path = None

    try:
        # If it's a video file, extract audio first
        if file_path.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv']:
            temp_audio_path = extract_audio_from_video(file_path)
            if temp_audio_path is None:
                print("\n❌ Failed to extract audio from video")
                return
            audio_path = temp_audio_path
        else:
            audio_path = file_path

        # Perform transcription with timestamps
        segments, full_text = transcribe_with_timestamps(audio_path, whisper_model)

        # Display the timestamped transcript
        display_transcript(segments)

        # Generate and display summary
        print_section("AI-Generated Summary")
        summary = generate_summary(llm, full_text)
        print(f"\n{summary}\n")

        # Display statistics
        print_section("Transcription Statistics")
        total_duration = segments[-1]['end'] if segments else "00:00:00.000"
        file_type = "Video" if file_path.suffix.lower() in ['.mp4', '.mov', '.avi', '.mkv'] else "Audio"
        print(f"\n📊 Source file: {file_path.name} ({file_type})")
        print(f"📊 Duration: {total_duration}")
        print(f"📊 Total segments: {len(segments)}")
        print(f"📊 Total words: {len(full_text.split())}")
        print(f"📊 Total characters: {len(full_text)}")

        print("\n✓ Module 8 complete")

    finally:
        # Clean up temporary audio file if it was created
        if temp_audio_path and temp_audio_path.exists():
            temp_audio_path.unlink()
            print("\n🧹 Cleaned up temporary audio file")


if __name__ == "__main__":
    main()
