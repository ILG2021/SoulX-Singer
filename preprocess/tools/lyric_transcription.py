import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import librosa
import numpy as np


def _build_words_with_gaps(raw_words, raw_timestamps, wav_fn: str):
    words, word_durs = [], []
    wav_len = librosa.get_duration(path=wav_fn)
    prev = 0.0
    for w, t in zip(raw_words, raw_timestamps):
        s = max(prev, float(t[0]))
        e = min(wav_len, float(t[1]))
        if e <= s:
            continue
        if s > prev:
            words.append("<SP>")
            word_durs.append(s - prev)
        words.append(w)
        word_durs.append(e - s)
        prev = e

    if wav_len > prev:
        if len(words) == 0:
            words.append("<SP>")
            word_durs.append(wav_len)
            return words, word_durs
        if words[-1] != "<SP>":
            words.append("<SP>")
            word_durs.append(wav_len - prev)
        else:
            word_durs[-1] += wav_len - prev

    return words, word_durs

def _word_dur_post_process(words, word_durs, f0):
    """Post-process word durations using f0 to better place silences.
    """
    # f0 time grid parameters
    sr = 24000  # f0 sample rate
    hop_length = 480  # f0 hop length

    # Convert word durations (seconds) to frame boundaries on the f0 grid.
    boundaries = np.cumsum([
        0,
        *[
            int(dur * sr / hop_length)
            for dur in word_durs
        ],
    ]).tolist()

    sil_tolerance = 5   # tolerance frames for silence detection
    ext_tolerance = 5   # tolerance frames for vocal extension

    new_words: list[str] = []
    new_word_durs: list[float] = []
    if words:
        new_words.append(words[0])
        new_word_durs.append(word_durs[0])

    for i in range(1, len(words)):
        word = words[i]
        if word == "<SP>":
            start_frame = boundaries[i]
            end_frame = min(boundaries[i + 1], len(f0))

            num_frames = end_frame - start_frame
            frame_idx = start_frame

            # Find first region with at least 5 consecutive "unvoiced" frames.
            unvoiced_count = 0
            while frame_idx < end_frame:
                if f0[frame_idx] <= 1:  # unvoiced
                    unvoiced_count += 1
                    if unvoiced_count >= sil_tolerance:
                        frame_idx -= sil_tolerance - 1  # back to the last voiced frame
                        break
                else:
                    unvoiced_count = 0
                frame_idx += 1

            voice_frames = frame_idx - start_frame

            if voice_frames >= int(num_frames * 0.9):  # over 90% voiced
                # Treat the whole "<SP>" as silence and merge into previous word.
                new_word_durs[-1] += word_durs[i]
            elif voice_frames >= ext_tolerance:  # over 5 frames voiced
                # Split the "<SP>" into two parts: leading silence and tail kept as "<SP>".
                dur = voice_frames * hop_length / sr
                new_word_durs[-1] += dur
                new_words.append("<SP>")
                new_word_durs.append(word_durs[i] - dur)
            else:
                # Too short to adjust, keep as-is.
                new_words.append(word)
                new_word_durs.append(word_durs[i])
        else:
            new_words.append(word)
            new_word_durs.append(word_durs[i])

    return new_words, new_word_durs


class LyricTranscriber:
    """Run Qwen in its own Transformers environment, once per recording."""

    languages = {"Mandarin": "Chinese", "Cantonese": "Cantonese", "English": "English"}

    def __init__(self, model_dir, device="cuda"):
        self.model_dir = Path(model_dir).resolve()
        self.device = device

    def process_batch(self, paths, language):
        if not paths:
            return []
        if language not in self.languages:
            raise ValueError(f"Unsupported language: {language}")
        root = Path(__file__).resolve().parents[2]
        executable = root / ".venv-qwen" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        python = Path(os.environ.get("QWEN_ASR_PYTHON", executable))
        if not python.is_file():
            raise FileNotFoundError(f"Missing Qwen Python at {python}. See preprocess/README.md")
        request = {
            "paths": [str(Path(path).resolve()) for path in paths],
            "language": self.languages[language],
            "device": self.device,
            "model_dir": str(self.model_dir),
        }
        worker = Path(__file__).with_name("qwen_worker.py")
        with TemporaryDirectory() as folder:
            output = Path(folder) / "timestamps.json"
            subprocess.run(
                [str(python), "-I", str(worker), str(output)],
                input=json.dumps(request).encode(), check=True,
            )
            results = json.loads(output.read_text(encoding="utf-8"))

        lyrics = []
        for path, items in zip(paths, results, strict=True):
            words, durs = _build_words_with_gaps(
                [item[0] for item in items], [item[1:] for item in items], path
            )
            f0_path = Path(path).with_name(Path(path).stem + "_f0.npy")
            if f0_path.exists():
                words, durs = _word_dur_post_process(words, durs, np.load(f0_path))
            lyrics.append((words, durs))
        return lyrics

    def process(self, wav_fn, language="Mandarin"):
        return self.process_batch([wav_fn], language)[0]
