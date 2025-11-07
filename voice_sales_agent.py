# voice_sales_agent.py
import os
import io
import time
import json
import base64
import asyncio
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

import sounddevice as sd
import soundfile as sf
from pydub import AudioSegment
AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"
import simpleaudio as sa
import httpx
import keyboard   # for push-to-talk on Windows

# Sarvam
from sarvamai import AsyncSarvamAI, AudioOutput

# Import your agent pipeline's run_workflow and WorkflowInput
# Make sure your existing agent code is saved in `agent_pipeline.py`
# and exposes `async def run_workflow(workflow_input: WorkflowInput)`
# If it's different, adapt this import accordingly.
try:
    from agent_pipeline import run_workflow, WorkflowInput
except Exception as e:
    raise RuntimeError("Could not import run_workflow from agent_pipeline.py. "
                       "Make sure your agent pipeline is in that file and exposes 'run_workflow' and 'WorkflowInput'.") from e

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SARVAM_API_KEY = os.getenv("sarvam_api_key")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY missing in environment")
if not SARVAM_API_KEY:
    raise RuntimeError("sarvam_api_key missing in environment")

BASE_DIR = Path(__file__).parent.resolve()
RECORDINGS_DIR = BASE_DIR / "recordings"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

# Audio settings
SAMPLE_RATE = 24000  # 16k/24k ok for whisper. 24000 chosen for quality.
CHANNELS = 1

# OpenAI transcription endpoint (we use httpx multipart)
OPENAI_TRANSCRIBE_URL = "https://api.openai.com/v1/audio/transcriptions"
# OPENAI_REALTIME_URL = "https://api.openai.com/v1/realtime"


# Utility: timestamped filename
def ts_name(prefix: str, ext: str):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    return f"{prefix}_{ts}.{ext}"

# Record audio to a WAV file until stop_event is set.
def record_to_file(wav_path: Path, stop_event):
    """Record from default mic until stop_event is set. Writes WAV file to wav_path."""
    frames = []
    # callback-based recording with non-blocking stream
    def callback(indata, frames_count, time_info, status):
        if status:
            print(f"Recording status: {status}", flush=True)
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback):
        print("Recording... (release spacebar to stop)", flush=True)
        while not stop_event.is_set():
            sd.sleep(100)  # tiny sleep so loop isn't busy

    # concatenate and write file
    import numpy as np
    audio = np.concatenate(frames, axis=0)
    sf.write(wav_path, audio, SAMPLE_RATE)
    print(f"Saved input WAV: {wav_path}", flush=True)

# Convert wav -> mp3 using pydub (requires ffmpeg)
# def convert_wav_to_mp3(wav_path: Path, mp3_path: Path):
#     audio = AudioSegment.from_wav(str(wav_path))
#     audio.export(str(mp3_path), format="mp3")
#     return mp3_path

# Convert mp3 -> wav (for playback) using pydub
def convert_mp3_to_wav(mp3_path: Path, wav_out_path: Path):
    audio = AudioSegment.from_file(str(mp3_path), format="mp3")
    audio.export(str(wav_out_path), format="wav")
    return wav_out_path

# Play WAV file using simpleaudio (blocking until finished)
def play_wav_file(wav_path: Path):
    data, fs = sf.read(str(wav_path), dtype='int16')
    play_obj = sa.play_buffer(data.tobytes(), num_channels=1, bytes_per_sample=2, sample_rate=fs)
    play_obj.wait_done()

# Transcribe file via OpenAI transcription endpoint (async)
async def transcribe_via_openai(file_path: Path, model: str = "gpt-4o-transcribe"):
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    async with httpx.AsyncClient(timeout=120.0) as client:
        files = {
            "file": (file_path.name, file_path.read_bytes(), "application/octet-stream"),
            "model": (None, model)
        }
        resp = await client.post(OPENAI_TRANSCRIBE_URL, headers=headers, files=files)
        if resp.status_code != 200:
            raise RuntimeError(f"Transcription failed: {resp.status_code} {resp.text}")
        data = resp.json()
        text = data.get("text", "")
        detected_lang = data.get("language") or data.get("language_code") or None
        return text, detected_lang

# Transcribe file via Sarvam Speech-to-Text (async)
async def transcribe_via_sarvam(file_path: Path, model: str = "saarika:v2.5", language: str = "auto"):
    """
    Transcribes an audio file using Sarvam Speech-to-Text API.
    Use this for pre-recorded files (not live microphone input).
    """
    client = AsyncSarvamAI(api_subscription_key=SARVAM_API_KEY)
    try:
        # Read binary audio
        with open(file_path, "rb") as f:
            audio_bytes = f.read()
        # Send transcription request
        result = await client.speech_to_text.transcribe(
            file=open(file_path, "rb"),
            model=model,
            language_code=language
        )
        print("#################",result)

        # Extract transcript text
        transcript_text = getattr(result, "transcript", "")
        detected_lang = getattr(result, "language_code", language)

        return transcript_text.strip(), detected_lang

    except Exception as e:
        raise RuntimeError(f"Sarvam STT error: {e}")


# Sarvam TTS streaming saver (async)
async def sarvam_tts_save(text: str, out_mp3_path: Path, model: str = "bulbul:v2", language: str = "hi-IN", speaker: str = "abhilash"):
    client = AsyncSarvamAI(api_subscription_key=SARVAM_API_KEY)
    chunk_count = 0
    try:
        async with client.text_to_speech_streaming.connect(model=model) as ws:
            await ws.configure(target_language_code=language, speaker=speaker)
            await ws.convert(text)
            await ws.flush()
            with open(out_mp3_path, "wb") as f:
                async for message in ws:
                    if isinstance(message, AudioOutput):
                        chunk_count += 1
                        data_b64 = message.data.audio
                        f.write(base64.b64decode(data_b64))
                        f.flush()
    except Exception as e:
        raise RuntimeError(f"Sarvam error: {e}")
    return {"saved_to": str(out_mp3_path), "chunks": chunk_count}

# Main flow (async)
async def handle_turn(wav_in_path: Path, prefer_speaker: str = "abhilash"):
    # 1) transcribe using OpenAI (gpt-4o-transcribe)
    print("Transcribing audio...", flush=True)
    try:
        # transcript, detected_lang = await transcribe_via_openai(wav_in_path, model="whisper-1")
        transcript, detected_lang = await transcribe_via_sarvam(wav_in_path, model="saarika:v2.5", language="unknown")

    except Exception as e:
        print(f"Transcription failed: {e}", flush=True)
        return

    print(f"Human Message: {transcript}", flush=True)

    # 2) run agent-builder workflow
    try:
        # create WorkflowInput same shape as your pipeline expects.
        wf_input = WorkflowInput(input_as_text=transcript)
        conv_result = await run_workflow(wf_input)
    except Exception as e:
        print(f"Agent pipeline error: {e}", flush=True)
        return

    # normalize reply text
    if isinstance(conv_result, dict) and "output_text" in conv_result:
        reply_text = conv_result["output_text"]
    elif isinstance(conv_result, dict) and conv_result.get("failed"):
        reply_text = "Sorry, I can't help with that request."
    else:
        reply_text = str(conv_result)

    print(f"AI Response: {reply_text}", flush=True)

    # 3) Sarvam TTS: determine language for TTS
    tts_lang = detected_lang or "hi-IN"
    out_mp3 = RECORDINGS_DIR / ts_name("out", "mp3")
    tts_info = await sarvam_tts_save(reply_text, out_mp3, model="bulbul:v2", language=tts_lang, speaker=prefer_speaker)
    print(f"TTS saved: {tts_info['saved_to']}", flush=True)

    # 4) Convert out_mp3 -> wav for playback
    out_wav = RECORDINGS_DIR / (out_mp3.stem + ".wav")
    convert_mp3_to_wav(out_mp3, out_wav)

    # 5) Play
    print("Playing AI reply...", flush=True)
    play_wav_file(out_wav)
    print("Playback finished.", flush=True)

# Entry: push-to-talk loop
if __name__ == "__main__":
    print("Voice Sales Agent — Push-to-Talk demo (Windows)")
    print("Hold SPACEBAR to talk. Release SPACEBAR to stop and process.")
    print("Press ESC to exit.")
    print("Make sure your microphone is configured. Sample rate:", SAMPLE_RATE)
    print()

    RECORDINGS_DIR = RECORDINGS_DIR  # already defined above

    # Events and state
    from threading import Event, Thread

    stop_flag = Event()
    recording_thread = None

    def on_space_down(e):
      
        global recording_thread, stop_flag
        if recording_thread and recording_thread.is_alive():
            return
        stop_flag.clear()
        wav_name = ts_name("in", "wav")
        wav_path = RECORDINGS_DIR / wav_name

        def recorder_target():
            try:
                record_to_file(wav_path, stop_flag)
            except Exception as ex:
                print(f"Recording error: {ex}", flush=True)

        recording_thread = Thread(target=recorder_target, daemon=True)
        recording_thread.start()
        # save current path for processing on release
        keyboard.recording_current_wav = wav_path

    def on_space_up(e):
        # stop recording
        global stop_flag, recording_thread
        stop_flag.set()
        if recording_thread:
            recording_thread.join(timeout=5)
        wav_path = getattr(keyboard, "recording_current_wav", None)
        if wav_path is None or not wav_path.exists():
            print("No recorded file found.", flush=True)
            return

        # Also create mp3 copy of input
        # in_mp3 = RECORDINGS_DIR / (wav_path.stem + ".mp3")
        # try:
        #     convert_wav_to_mp3(wav_path, in_mp3)
        #     print(f"Saved input mp3: {in_mp3}", flush=True)
        # except Exception as e:
        #     print(f"Warning: could not convert input to mp3: {e}", flush=True)

        # process (transcribe -> agent -> TTS -> play) asynchronously
        asyncio.run(handle_turn(wav_path, prefer_speaker="abhilash"))

    # register keyboard hooks
    try:
        keyboard.on_press_key("space", on_space_down)
        keyboard.on_release_key("space", on_space_up)
        print("Ready. Hold SPACE to speak. Press ESC to quit.")
        # wait until esc pressed
        keyboard.wait("esc")
        print("Exiting — bye.")
    except Exception as kb_e:
        print("Keyboard hooks failed (permission issue?). Falling back to manual Enter mode.")
        print("Manual mode: press Enter to start, press Enter again to stop recording. Type 'quit' to exit.")
        while True:
            cmd = input("Press Enter to start recording (or type 'quit'):")
            if cmd.strip().lower() == "quit":
                break
            # start
            from threading import Event, Thread
            stop_flag = Event()
            wav_path = RECORDINGS_DIR / ts_name("in", "wav")
            def recorder_target():
                record_to_file(wav_path, stop_flag)
            recording_thread = Thread(target=recorder_target, daemon=True)
            recording_thread.start()
            input("Recording... press Enter to stop.")
            stop_flag.set()
            recording_thread.join(timeout=5)
            # convert input to mp3
            # in_mp3 = RECORDINGS_DIR / (wav_path.stem + ".mp3")
            # try:
            #     convert_wav_to_mp3(wav_path, in_mp3)
            #     print(f"Saved input mp3: {in_mp3}", flush=True)
            # except Exception as e:
            #     print(f"Warning: mp3 convert failed: {e}", flush=True)
            # process
            asyncio.run(handle_turn(wav_path, prefer_speaker="karun"))

    print("Program terminated.")
