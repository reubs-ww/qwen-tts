from mlx_audio.tts.generate import generate_audio
from mlx_audio.tts.utils import load_model
import gradio as gr
import os
import re
import gc
import shutil
import time
import wave
import subprocess
import warnings
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# Configuration
BASE_OUTPUT_DIR = os.path.join(os.getcwd(), "outputs")
MODELS_DIR = os.path.join(os.getcwd(), "models")
VOICES_DIR = os.path.join(os.getcwd(), "voices")
SAMPLE_RATE = 24000
FILENAME_MAX_LEN = 20

# Model folders by (size, mode)
MODEL_FOLDERS = {
    ("pro", "custom"): "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
    ("pro", "design"): "Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
    ("pro", "clone"):  "Qwen3-TTS-12Hz-1.7B-Base-8bit",
    ("lite", "custom"): "Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    ("lite", "design"): "Qwen3-TTS-12Hz-0.6B-VoiceDesign-8bit",
    ("lite", "clone"):  "Qwen3-TTS-12Hz-0.6B-Base-8bit",
}

OUTPUT_SUBFOLDERS = {
    "custom": "CustomVoice",
    "design": "VoiceDesign",
    "clone": "Clones",
}

ALL_SPEAKERS = [
    "Ryan", "Aiden", "Ethan", "Chelsie", "Serena", "Vivian",
    "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee",
]

SPEED_MAP = {
    "Normal (1.0x)": 1.0,
    "Fast (1.3x)": 1.3,
    "Slow (0.8x)": 0.8,
}

# Model cache
_model_cache = {}


def get_smart_path(folder_name):
    full_path = os.path.join(MODELS_DIR, folder_name)
    if not os.path.exists(full_path):
        return None
    snapshots_dir = os.path.join(full_path, "snapshots")
    if os.path.exists(snapshots_dir):
        subfolders = [f for f in os.listdir(
            snapshots_dir) if not f.startswith('.')]
        if subfolders:
            return os.path.join(snapshots_dir, subfolders[0])
    return full_path


def get_cached_model(folder_name):
    if folder_name in _model_cache:
        return _model_cache[folder_name]
    model_path = get_smart_path(folder_name)
    if not model_path:
        raise FileNotFoundError(f"Model not found: {folder_name}")
    model = load_model(model_path)
    _model_cache[folder_name] = model
    return model


def save_output(temp_folder, subfolder, text_snippet):
    save_path = os.path.join(BASE_OUTPUT_DIR, subfolder)
    os.makedirs(save_path, exist_ok=True)

    timestamp = datetime.now().strftime("%H-%M-%S")
    clean_text = re.sub(
        r'[^\w\s-]', '', text_snippet)[:FILENAME_MAX_LEN].strip().replace(' ', '_') or "audio"
    filename = f"{timestamp}_{clean_text}.wav"
    final_path = os.path.join(save_path, filename)

    source_file = os.path.join(temp_folder, "audio_000.wav")
    if os.path.exists(source_file):
        shutil.move(source_file, final_path)
    if os.path.exists(temp_folder):
        shutil.rmtree(temp_folder, ignore_errors=True)
    return final_path


def convert_audio_if_needed(input_path):
    if not input_path or not os.path.exists(input_path):
        return None
    _, ext = os.path.splitext(input_path)
    if ext.lower() == ".wav":
        try:
            with wave.open(input_path, 'rb') as f:
                if f.getnchannels() > 0:
                    return input_path
        except wave.Error:
            pass
    temp_wav = os.path.join(
        os.getcwd(), f"temp_convert_{int(time.time())}.wav")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", input_path,
           "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", temp_wav]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE)
        return temp_wav
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_saved_voices():
    if not os.path.exists(VOICES_DIR):
        return []
    voices = [f.replace(".wav", "")
              for f in os.listdir(VOICES_DIR) if f.endswith(".wav")]
    return sorted(voices)


# --- Generate functions ---

def generate_custom(model_size, speaker, emotion, speed_label, text):
    if not text.strip():
        return None, "Please enter text to speak."
    folder = MODEL_FOLDERS[(model_size, "custom")]
    speed = SPEED_MAP[speed_label]
    start = time.time()
    try:
        model = get_cached_model(folder)
        temp_dir = f"temp_{int(time.time())}"
        generate_audio(model=model, text=text, voice=speaker,
                       instruct=emotion or "Normal tone", speed=speed,
                       output_path=temp_dir)
        out_path = save_output(temp_dir, OUTPUT_SUBFOLDERS["custom"], text)
        elapsed = time.time() - start
        return out_path, f"Generated in {elapsed:.1f}s"
    except Exception as e:
        return None, f"Error: {e}"


def generate_design(model_size, description, text):
    if not text.strip():
        return None, "Please enter text to speak."
    if not description.strip():
        return None, "Please enter a voice description."
    folder = MODEL_FOLDERS[(model_size, "design")]
    start = time.time()
    try:
        model = get_cached_model(folder)
        temp_dir = f"temp_{int(time.time())}"
        generate_audio(model=model, text=text, instruct=description,
                       output_path=temp_dir)
        out_path = save_output(temp_dir, OUTPUT_SUBFOLDERS["design"], text)
        elapsed = time.time() - start
        return out_path, f"Generated in {elapsed:.1f}s"
    except Exception as e:
        return None, f"Error: {e}"


def generate_clone_quick(model_size, ref_audio_path, ref_transcript, text):
    if not text.strip():
        return None, "Please enter text to speak."
    if not ref_audio_path:
        return None, "Please upload a reference audio file."
    wav_path = convert_audio_if_needed(ref_audio_path)
    if not wav_path:
        return None, "Could not process reference audio. Is ffmpeg installed?"
    folder = MODEL_FOLDERS[(model_size, "clone")]
    start = time.time()
    try:
        model = get_cached_model(folder)
        temp_dir = f"temp_{int(time.time())}"
        generate_audio(model=model, text=text, ref_audio=wav_path,
                       ref_text=ref_transcript or ".",
                       output_path=temp_dir)
        out_path = save_output(temp_dir, OUTPUT_SUBFOLDERS["clone"], text)
        elapsed = time.time() - start
        # Clean up temp wav if we created one
        if wav_path != ref_audio_path and os.path.exists(wav_path):
            os.remove(wav_path)
        return out_path, f"Generated in {elapsed:.1f}s"
    except Exception as e:
        return None, f"Error: {e}"


def generate_clone_saved(model_size, voice_name, text):
    if not text.strip():
        return None, "Please enter text to speak."
    if not voice_name:
        return None, "Please select a saved voice."
    ref_audio = os.path.join(VOICES_DIR, f"{voice_name}.wav")
    ref_text = "."
    txt_path = os.path.join(VOICES_DIR, f"{voice_name}.txt")
    if os.path.exists(txt_path):
        with open(txt_path, 'r', encoding='utf-8') as f:
            ref_text = f.read().strip() or "."
    folder = MODEL_FOLDERS[(model_size, "clone")]
    start = time.time()
    try:
        model = get_cached_model(folder)
        temp_dir = f"temp_{int(time.time())}"
        generate_audio(model=model, text=text, ref_audio=ref_audio,
                       ref_text=ref_text, output_path=temp_dir)
        out_path = save_output(temp_dir, OUTPUT_SUBFOLDERS["clone"], text)
        elapsed = time.time() - start
        return out_path, f"Generated in {elapsed:.1f}s"
    except Exception as e:
        return None, f"Error: {e}"


def enroll_voice(name, audio_path, transcript):
    if not name.strip():
        return "Please enter a voice name."
    if not audio_path:
        return "Please upload a reference audio file."
    safe_name = re.sub(r'[^\w\s-]', '', name).strip().replace(' ', '_')
    if not safe_name:
        return "Invalid voice name."
    wav_path = convert_audio_if_needed(audio_path)
    if not wav_path:
        return "Could not process audio. Is ffmpeg installed?"
    os.makedirs(VOICES_DIR, exist_ok=True)
    target_wav = os.path.join(VOICES_DIR, f"{safe_name}.wav")
    target_txt = os.path.join(VOICES_DIR, f"{safe_name}.txt")
    shutil.copy(wav_path, target_wav)
    with open(target_txt, "w", encoding='utf-8') as f:
        f.write(transcript.strip() if transcript else ".")
    if wav_path != audio_path and os.path.exists(wav_path):
        os.remove(wav_path)
    return f"Voice '{safe_name}' saved successfully."


def refresh_voices():
    return gr.update(choices=get_saved_voices())


# --- Build UI ---

def build_app():
    with gr.Blocks(title="Qwen3-TTS", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Qwen3-TTS")

        model_size = gr.Radio(
            choices=["pro", "lite"],
            value="pro",
            label="Model Size",
            info="Pro (1.7B) = better quality | Lite (0.6B) = faster",
        )

        with gr.Tabs():
            # --- Tab 1: Custom Voice ---
            with gr.Tab("Custom Voice"):
                with gr.Row():
                    with gr.Column():
                        cv_speaker = gr.Dropdown(
                            choices=ALL_SPEAKERS, value="Vivian",
                            label="Speaker",
                        )
                        cv_emotion = gr.Textbox(
                            label="Emotion Instruction",
                            placeholder="e.g. Sad and crying, speaking slowly",
                        )
                        cv_speed = gr.Radio(
                            choices=list(SPEED_MAP.keys()),
                            value="Normal (1.0x)",
                            label="Speed",
                        )
                        cv_text = gr.Textbox(
                            label="Text to Speak", lines=4,
                            placeholder="Enter text here...",
                        )
                        cv_btn = gr.Button("Generate", variant="primary")
                    with gr.Column():
                        cv_audio = gr.Audio(label="Output", type="filepath")
                        cv_status = gr.Textbox(
                            label="Status", interactive=False)

                cv_btn.click(
                    fn=generate_custom,
                    inputs=[model_size, cv_speaker,
                            cv_emotion, cv_speed, cv_text],
                    outputs=[cv_audio, cv_status],
                )

            # --- Tab 2: Voice Design ---
            with gr.Tab("Voice Design"):
                with gr.Row():
                    with gr.Column():
                        vd_desc = gr.Textbox(
                            label="Voice Description",
                            placeholder="e.g. A warm, deep male voice with a calm tone",
                            lines=2,
                        )
                        vd_text = gr.Textbox(
                            label="Text to Speak", lines=4,
                            placeholder="Enter text here...",
                        )
                        vd_btn = gr.Button("Generate", variant="primary")
                    with gr.Column():
                        vd_audio = gr.Audio(label="Output", type="filepath")
                        vd_status = gr.Textbox(
                            label="Status", interactive=False)

                vd_btn.click(
                    fn=generate_design,
                    inputs=[model_size, vd_desc, vd_text],
                    outputs=[vd_audio, vd_status],
                )

            # --- Tab 3: Voice Cloning ---
            with gr.Tab("Voice Cloning"):
                with gr.Tabs():
                    # Quick Clone
                    with gr.Tab("Quick Clone"):
                        with gr.Row():
                            with gr.Column():
                                qc_audio = gr.Audio(
                                    label="Reference Audio",
                                    type="filepath",
                                )
                                qc_transcript = gr.Textbox(
                                    label="Transcript",
                                    placeholder="Type exactly what the reference audio says (optional but improves quality)",
                                )
                                qc_text = gr.Textbox(
                                    label="Text to Speak", lines=4,
                                    placeholder="Enter text here...",
                                )
                                qc_btn = gr.Button(
                                    "Generate", variant="primary")
                            with gr.Column():
                                qc_out = gr.Audio(
                                    label="Output", type="filepath")
                                qc_status = gr.Textbox(
                                    label="Status", interactive=False)

                        qc_btn.click(
                            fn=generate_clone_quick,
                            inputs=[model_size, qc_audio,
                                    qc_transcript, qc_text],
                            outputs=[qc_out, qc_status],
                        )

                    # Saved Voices
                    with gr.Tab("Saved Voices"):
                        with gr.Row():
                            with gr.Column():
                                sv_dropdown = gr.Dropdown(
                                    choices=get_saved_voices(),
                                    label="Voice",
                                )
                                sv_refresh = gr.Button(
                                    "Refresh List", size="sm")
                                sv_text = gr.Textbox(
                                    label="Text to Speak", lines=4,
                                    placeholder="Enter text here...",
                                )
                                sv_btn = gr.Button(
                                    "Generate", variant="primary")
                            with gr.Column():
                                sv_out = gr.Audio(
                                    label="Output", type="filepath")
                                sv_status = gr.Textbox(
                                    label="Status", interactive=False)

                        sv_refresh.click(fn=refresh_voices,
                                         outputs=[sv_dropdown])
                        sv_btn.click(
                            fn=generate_clone_saved,
                            inputs=[model_size, sv_dropdown, sv_text],
                            outputs=[sv_out, sv_status],
                        )

                    # Enroll Voice
                    with gr.Tab("Enroll Voice"):
                        with gr.Row():
                            with gr.Column():
                                ev_name = gr.Textbox(
                                    label="Voice Name",
                                    placeholder="e.g. Boss, Mom, Friend",
                                )
                                ev_audio = gr.Audio(
                                    label="Reference Audio",
                                    type="filepath",
                                )
                                ev_transcript = gr.Textbox(
                                    label="Transcript",
                                    placeholder="Type exactly what the audio says",
                                )
                                ev_btn = gr.Button(
                                    "Save Voice", variant="primary")
                            with gr.Column():
                                ev_status = gr.Textbox(
                                    label="Status", interactive=False)

                        ev_btn.click(
                            fn=enroll_voice,
                            inputs=[ev_name, ev_audio,
                                    ev_transcript], outputs=[ev_status],
                        )

    return app


if __name__ == "__main__":
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    os.makedirs(VOICES_DIR, exist_ok=True)
    app = build_app()
    app.launch()
