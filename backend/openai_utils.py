import os
import tempfile
import wave
import audioop
import re
from openai import OpenAI
from dotenv import load_dotenv
from typing import Tuple, Dict, Any
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def summarize_text(text: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Summarize the following text in one short sentence."},
            {"role": "user", "content": text}
        ],
        max_tokens=40,
        temperature=0.2
    )
    return resp.choices[0].message.content.strip()

def get_embedding(text: str) -> list[float]:
    resp = client.embeddings.create(model="text-embedding-3-small", input=text)
    return resp.data[0].embedding

def _ensure_wav_16k_mono(path: str) -> Tuple[str, float]:
    """Attempt minimal processing (pure stdlib) to ensure 16k mono PCM WAV.
    Returns (processed_path, duration_seconds).
    If input already suitable, returns original path.
    """
    try:
        with wave.open(path, 'rb') as wf:
            params = wf.getparams()  # nchannels, sampwidth, framerate, nframes, comptype, compname
            nch, sw, fr, nf, *_ = params
            duration = nf / fr if fr else 0.0
            raw = wf.readframes(nf)

        changed = False
        target_rate = 16000
        target_channels = 1

        # Convert stereo -> mono
        if nch != target_channels:
            try:
                raw = audioop.tomono(raw, sw, 0.5, 0.5)
                nch = 1
                changed = True
            except Exception:
                pass

        # Resample
        if fr != target_rate:
            try:
                raw, _ = audioop.ratecv(raw, sw, nch, fr, target_rate, None)
                fr = target_rate
                changed = True
            except Exception:
                pass

        # If we changed anything, write a new wav
        if changed:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_proc.wav")
            with wave.open(tmp.name, 'wb') as out:
                out.setnchannels(nch)
                out.setsampwidth(sw)
                out.setframerate(fr)
                out.writeframes(raw)
            return tmp.name, duration
        else:
            return path, duration
    except Exception:
        return path, 0.0


def transcribe_audio(audio_file_path: str) -> str:
    """Transcribe audio file using Whisper with preprocessing & diagnostics.

    Steps:
      1. Convert to normalized 16k mono wav.
      2. Provide basic diagnostics if audio too short.
    """
    try:
        processed_path, duration = _ensure_wav_16k_mono(audio_file_path)
        if duration < 0.6:
            return "Error: Audio too short for reliable transcription. Please speak a full sentence."
        with open(processed_path, "rb") as af:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=af,
                language="en",
                prompt=(
                    "Context: user is recalling personal daily memories, meetings with people, names like Ahmad, "
                    "Sarah, John. Accurately capture names."
                ),
                response_format="text",
                temperature=0.0
            )
        if processed_path != audio_file_path:
            try:
                os.remove(processed_path)
            except OSError:
                pass
        return transcript.strip() if transcript else "Could not transcribe audio"
    except Exception as e:
        return f"Error: Could not transcribe audio - {str(e)}"


def transcribe_audio_verbose(audio_file_path: str) -> Dict[str, Any]:
    """Verbose transcription with diagnostics and a fallback second pass.

    Returns dict:
      {
        'text': str,                # final transcript or error
        'duration': float,          # seconds (best-effort if wav)
        'attempts': int,            # how many API calls made
        'format': str,              # detected container signature
        'fallback_used': bool,      # whether second attempt executed
        'notes': list[str]          # diagnostic notes
      }
    """
    notes: list[str] = []

    # Detect simple header signature
    header_hex = ''
    try:
        with open(audio_file_path, 'rb') as fh:
            sig = fh.read(32)
            import binascii
            header_hex = binascii.hexlify(sig[:16]).decode()
        if sig.startswith(b'RIFF'):
            fmt = 'wav'
        elif sig.startswith(b'ID3') or sig[0:2] in (b'\xff\xfb', b'\xff\xf3', b'\xff\xf2'):
            fmt = 'mp3'
        elif sig.startswith(b'OggS'):
            fmt = 'ogg'
        elif sig.startswith(b'\x1a\x45\xdf\xa3'):
            fmt = 'matroska/webm'
        else:
            fmt = 'unknown'
    except Exception:
        fmt = 'unknown'
        notes.append('Could not read header for format detection.')

    # If wav try minimal processing for duration info
    duration = 0.0
    processed_path = audio_file_path
    if fmt == 'wav':
        processed_path, duration = _ensure_wav_16k_mono(audio_file_path)
    else:
        notes.append(f'Non-wav format ({fmt}); sending raw container directly.')
        # Ensure file extension matches container hint for OpenAI (webm/ogg/mp3)
        # If user saved as .wav but header says otherwise, make a temp copy with appropriate extension.
        container_ext_map = {
            'matroska/webm': '.webm',
            'ogg': '.ogg',
            'mp3': '.mp3'
        }
        desired_ext = container_ext_map.get(fmt)
        if desired_ext and not audio_file_path.lower().endswith(desired_ext):
            try:
                tmp_copy = tempfile.NamedTemporaryFile(delete=False, suffix=desired_ext)
                with open(audio_file_path, 'rb') as src, open(tmp_copy.name, 'wb') as dst:
                    dst.write(src.read())
                processed_path = tmp_copy.name
                notes.append(f'Re-wrapped/renamed file to {processed_path} for upload.')
            except Exception as e:
                notes.append(f'Could not rewrap container: {e}')

    if duration and duration < 0.6:
        notes.append('Audio duration below 0.6s threshold; may produce unreliable transcription.')

    def _call_whisper(prompt_variant: str) -> str:
        with open(processed_path, 'rb') as af:
            resp = client.audio.transcriptions.create(
                model="whisper-1",
                file=af,
                language="en",
                prompt=prompt_variant,
                response_format="text",
                temperature=0.0
            )
        return resp.strip() if resp else ''

    base_prompt = (
        "Context: user is recalling personal daily memories, meetings with people; names like Ahmad, "
        "Sarah, John. Accurately capture names exactly as spoken."
    )

    # Strategy change: first try WITHOUT prompt (avoid prompt echo), then with prompt if too short.

    attempts = 0
    transcript = ''
    fallback_used = False
    error_text = ''
    try:
        attempts += 1
        transcript = _call_whisper('')  # no prompt first
        if transcript and transcript.lower().strip().startswith("context: user is recalling"):
            notes.append('Prompt-like echo detected unexpectedly in no-prompt run.')
            transcript = ''
        if (not transcript) or len(transcript.strip()) <= 3:
            attempts += 1
            fallback_used = True
            notes.append('Second pass with context prompt due to empty/short first pass.')
            second = _call_whisper(base_prompt)
            # Detect prompt echo
            if second and second.lower().strip().startswith('context: user is recalling'):
                notes.append('Second pass prompt echo detected; discarding.')
            elif second and len(second.strip()) > len(transcript.strip()):
                transcript = second
                notes.append('Second pass improved transcript length.')
            else:
                notes.append('Second pass did not improve transcript.')
    except Exception as e:
        error_text = f'Error: {str(e)}'
        notes.append(error_text)

    if processed_path != audio_file_path and processed_path != audio_file_path:
        try:
            os.remove(processed_path)
        except OSError:
            pass

    final_text = transcript if transcript else (error_text or 'Could not transcribe audio')
    if not transcript:
        notes.append('Final transcript empty after attempts.')
    return {
        'text': final_text,
        'duration': duration,
        'attempts': attempts,
        'format': fmt,
        'fallback_used': fallback_used,
        'header_hex': header_hex,
        'notes': notes,
    }

def create_speech(text: str) -> str:
    """Create speech from text and return path to temporary audio file."""
    tts_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    audio_resp = client.audio.speech.create(model="tts-1", voice="alloy", input=text)
    tts_file.write(audio_resp.content)
    tts_file.close()
    return tts_file.name


def classify_distress(text: str) -> dict:
    """Language-agnostic distress classification (supports Arabic & other languages).

    Returns: { is_distress: bool, severity: int 0-3, reason: str }
    Severity scale:
      0 none / neutral
      1 mild (looking for item, slight worry)
      2 moderate (lost & concerned, repeated failure, confusion / disorientation)
      3 high (panic, urgent help, danger, self-harm intent)
    """
    # Detect Arabic script characters
    has_arabic = bool(re.search(r"[\u0600-\u06FF]", text))

    # Heuristic pattern-based baseline detection (Arabic + English)
    heuristic_rules = [
        # pattern, baseline severity, reason
        (r"\b(lost|can't find|cannot find|missing)\b", 1, "searching item"),
        (r"\b(glasses|keys|wallet|medicine|pills)\b", 1, "important item"),
        (r"\b(help|panic|urgent)\b", 3, "panic words"),
        # Arabic equivalents
        (r"ضاعت|فقدت|مفقود", 1, "lost item (ar)"),
        (r"لا أستطيع العثور|لا اجد|لا أجد", 1, "cannot find (ar)"),
        (r"نظارتي|مفاتيحي|محفظتي|دوائي|حبوب", 1, "important item (ar)"),
        (r"قلق|مقلق|خائف", 2, "anxiety (ar)"),
        (r"مساعدة|اسعاف|نجدة", 3, "help request (ar)"),
    ]
    baseline_severity = 0
    baseline_reasons = []
    lowered = text.lower()
    for pat, sev, why in heuristic_rules:
        if re.search(pat, lowered):
            baseline_severity = max(baseline_severity, sev)
            baseline_reasons.append(why)

    sys_instructions = (
        "You are a triage assistant. Output ONLY JSON with keys: is_distress (boolean), severity (0-3), reason. "
        "If text is Arabic or another language, understand it first silently. "
        "Severity rules: 0 neutral; 1 searching for misplaced item or mild worry; 2 repeated inability, confusion, rising concern; 3 panic, urgent help, danger, self-harm. "
        "NEVER return severity 0 when user explicitly expresses worry, loss of important item, or asks for help. "
        "If an important personal item is lost (e.g., glasses, keys, medicine) and user is concerned, choose at least severity 1. "
        "If multiple concern signals (lost + anxiety words) you may elevate to severity 2. "
        "Use severity 3 only for panic, urgent safety, or explicit danger."
    )

    few_shot_examples = (
        "Examples (JSON only answers shown):\n" 
        "Text: 'I lost my glasses again and I'm worried I can't go out' -> {\"is_distress\": true, \"severity\": 2, \"reason\": \"lost glasses worried\"}\n" 
        "Text: 'ضاعت نظارتي ولا أستطيع الخروج بدونها' -> {\"is_distress\": true, \"severity\": 2, \"reason\": \"lost glasses (ar)\"}\n" 
        "Text: 'أحتاج مساعدة حالاً لا أجد دوائي' -> {\"is_distress\": true, \"severity\": 3, \"reason\": \"urgent help medicine (ar)\"}\n" 
        "Text: 'Put my book on the table.' -> {\"is_distress\": false, \"severity\": 0, \"reason\": \"neutral\"}"
    )

    user_prompt = (
        few_shot_examples + "\nOriginal text: '''" + text + "'''\nReturn ONLY JSON."
    )

    import json

    def _attempt(prompt_user: str):
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": sys_instructions},
                {"role": "user", "content": prompt_user}
            ],
            max_tokens=120,
            temperature=0
        )
        return resp.choices[0].message.content.strip()

    try:
        raw = _attempt(user_prompt)
        # Strip code fences if any
        if raw.startswith('```'):
            raw = raw.strip('`')
            # remove potential language label
            raw = raw.split('\n', 1)[-1]
        try:
            data = json.loads(raw)
        except Exception:
            # Fallback: Re-ask with stricter wording
            fallback_prompt = user_prompt + "\nIf you added anything else, retry and output ONLY pure JSON object now."
            raw_fb = _attempt(fallback_prompt)
            cleaned = raw_fb.strip('`')
            if cleaned.startswith('{'):
                data = json.loads(cleaned)
            else:
                # Last resort default
                return {'is_distress': False, 'severity': 0, 'reason': 'parse_failure'}
        is_distress = bool(data.get('is_distress', False))
        parsed_sev = max(0, min(3, int(data.get('severity', 0) or 0)))
        reason = (data.get('reason', '') or '').strip()[:140]

        # Elevate severity if heuristics detected baseline higher
        if baseline_severity > 0:
            if not is_distress:
                is_distress = True  # heuristics say it's at least mild distress
            parsed_sev = max(parsed_sev, baseline_severity)
            if reason == '' or reason == 'neutral':
                reason = ', '.join(baseline_reasons)[:140]

        # Floor: if is_distress True but model gave 0, bump to at least 1
        if is_distress and parsed_sev == 0:
            parsed_sev = max(1, baseline_severity or 1)
            if reason == '' or reason == 'neutral':
                reason = (reason + ' item concern').strip()[:140]

        return {
            'is_distress': is_distress,
            'severity': parsed_sev,
            'reason': reason
        }
    except Exception as e:
        return {'is_distress': False, 'severity': 0, 'reason': f'classify_error: {e}'}
