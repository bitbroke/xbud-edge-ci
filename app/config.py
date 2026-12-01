import os
import json

def get_app_data_dir() -> str:
    """Return persistent user application data directory."""
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        app_dir = os.path.join(base, 'xbud', 'data')
    else:
        app_dir = os.path.expanduser('~/.xbud/data')
    os.makedirs(app_dir, exist_ok=True)
    return app_dir


def get_default_db_path() -> str:
    """Return default persistent database path."""
    return os.path.join(get_app_data_dir(), "xbud.db")


# Single source of truth for the English release ASR configuration.
# Evidence: reports/arm64_paired_20261018/RESULTS.md (Whisper Base, forced en)
# and reports/asr_model_select_win_20261201/. Sherpa is opt-in only.
RELEASE_ASR = {
    "asr_engine": "whisper",
    "language": "en",
    "model_path": "models/ggml-base.bin",
    "asr_model_sha256": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    "asr_threads": 4,
    "asr_beam_size": None,   # whisper.cpp CLI default (beam 5 / best-of 5)
    "asr_prompt": None,
    "asr_timeout_s": 15.0,
    "nlp_mode": "regex",
}


# Same-speaker gate for confirmations (audio/speaker_check.py). Thresholds from
# reports/speaker_check_20261201_v4 (FLEURS human speech, two-attempt policy).
SPEAKER_CHECK = {
    "speaker_check": True,
    "speaker_model_path": "models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    "speaker_model_sha256": "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
    "speaker_accept": 0.35,
    "speaker_reject": 0.15,
}


def build_speaker_verifier(get, resolve=lambda p: p):
    """SpeakerVerifier from config, or None when disabled. Enabled + missing model = startup error."""
    if not get("speaker_check", SPEAKER_CHECK["speaker_check"]):
        return None
    from audio.speaker_check import SpeakerVerifier
    path = resolve(get("speaker_model_path", SPEAKER_CHECK["speaker_model_path"]))
    default_path = get("speaker_model_path", SPEAKER_CHECK["speaker_model_path"]) == SPEAKER_CHECK["speaker_model_path"]
    sha = get("speaker_model_sha256", SPEAKER_CHECK["speaker_model_sha256"] if default_path else None)
    return SpeakerVerifier(model_path=path, model_sha256=sha,
                           accept=float(get("speaker_accept", SPEAKER_CHECK["speaker_accept"])),
                           reject=float(get("speaker_reject", SPEAKER_CHECK["speaker_reject"])))


class AppConfig:
    def __init__(self, config_path="config.json"):
        self.config_path = config_path
        self.data = {
            "model_path": RELEASE_ASR["model_path"],
            "asr_bin": "bin/main.exe" if os.name == "nt" else "bin/whisper-cli",
            "audio_input_device": None, # None means default
            "audio_output_device": None,
            "language": "en",
            "asr_engine": RELEASE_ASR["asr_engine"],
            "asr_model_dir": "models/sherpa-onnx-zipformer-en-2023-06-26",
            "asr_language": "en",
            "strict_real": True,
            "storage_dir": "data",
            "storage_limit_bytes": 1024 * 1024 * 50, # 50 MB
            "runtime_limits_s": 45,
            "asr_rate": 16000,
            "input_rate": 48000,
            "input_channels": 1
        }
        self.load()
        
    def load(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.data.update(json.load(f))
                
    def save(self):
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=4)
            
    def get(self, key, default=None):
        return self.data.get(key, default)
