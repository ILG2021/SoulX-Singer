import json
import shutil
import soundfile as sf
from pathlib import Path
import librosa

from preprocess.tools.f0_extraction import F0Extractor


class PreprocessPipeline:
    def __init__(
        self,
        device: str,
        language: str,
        save_dir: str,
        max_merge_duration: int = 60000,
        midi_transcribe: bool = True,
        *,
        model_dir: str | Path = "pretrained_models/SoulX-Singer-Preprocess",
    ):
        self.device = device
        self.language = language
        self.save_dir = save_dir
        self.max_merge_duration = max_merge_duration
        self.midi_transcribe = midi_transcribe

        model_dir = Path(model_dir)
        f0_model = model_dir / "rmvpe/rmvpe.pt"
        required_files = [f0_model]
        missing = [path for path in required_files if not path.is_file()]
        if missing:
            missing_paths = "\n  ".join(str(path.absolute()) for path in missing)
            download_files = " ".join(path.relative_to(model_dir).as_posix() for path in missing)
            raise FileNotFoundError(
                f"Missing SoulX-Singer preprocessing files:\n  {missing_paths}\n"
                f"Download them with:\n  hf download Soul-AILab/SoulX-Singer-Preprocess "
                f'{download_files} --local-dir "{model_dir.absolute()}"'
            )

        self.f0_extractor = F0Extractor(
            model_path=str(f0_model),
            device=device,
        )
        if self.midi_transcribe:
            from preprocess.tools.lyric_transcription import LyricTranscriber
            from preprocess.tools.note_transcription.model import NoteTranscriber
            from preprocess.tools.vocal_detection import VocalDetector

            self.vocal_detector = VocalDetector(
                cut_wavs_output_dir=  f"{save_dir}/cut_wavs",
            )
            self.lyric_transcriber = LyricTranscriber(model_dir, device)
            self.note_transcriber = NoteTranscriber(
                rosvot_model_path=str(model_dir / "rosvot/rosvot/model.pt"),
                rwbd_model_path=str(model_dir / "rosvot/rwbd/model.pt"),
                device=device
            )
        else:
            self.vocal_detector = None
            self.lyric_transcriber = None
            self.note_transcriber = None

    def run(
        self,
        audio_path: str,
        max_merge_duration: int = None,
        language: str = None,
    ) -> None:
        max_merge_duration = self.max_merge_duration if max_merge_duration is None else max_merge_duration
        language = self.language if language is None else language
        output_dir = Path(self.save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        vocal, sample_rate = librosa.load(audio_path, sr=None, mono=True)
        vocal_path = output_dir / "vocal.wav"
        sf.write(vocal_path, vocal, sample_rate)

        vocal_f0 = self.f0_extractor.process(str(vocal_path), f0_path=str(vocal_path).replace(".wav", "_f0.npy"))

        if not self.midi_transcribe or self.vocal_detector is None or self.lyric_transcriber is None or self.note_transcriber is None:
            return

        from preprocess.utils import convert_metadata, merge_short_segments

        segments = self.vocal_detector.process(str(vocal_path), f0=vocal_f0)
        metadata = []
        paths = [seg["wav_fn"] for seg in segments]
        for path in paths:
            self.f0_extractor.process(path, f0_path=path.replace(".wav", "_f0.npy"))
        lyrics = self.lyric_transcriber.process_batch(paths, language)
        for seg, (words, durs) in zip(segments, lyrics, strict=True):
            seg["words"] = words
            seg["word_durs"] = durs
            seg["language"] = language
            metadata.append(
                self.note_transcriber.process(seg, segment_info=seg)
            )

        merged = merge_short_segments(
            vocal,
            sample_rate,
            metadata,
            output_dir / "long_cut_wavs",
            max_duration_ms=max_merge_duration,
        )

        final_metadata = []

        for item in merged:
            self.f0_extractor.process(item.wav_fn, f0_path=item.wav_fn.replace(".wav", "_f0.npy"))
            final_metadata.append(convert_metadata(item))

        with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(final_metadata, f, ensure_ascii=False, indent=2)

        shutil.copy(output_dir / "metadata.json", audio_path.replace(".wav", ".json").replace(".mp3", ".json").replace(".flac", ".json"))


def main(args):
    pipeline = PreprocessPipeline(
        device=args.device,
        language=args.language,
        save_dir=args.save_dir,
        max_merge_duration=args.max_merge_duration,
        midi_transcribe=args.midi_transcribe,
    )
    pipeline.run(
        audio_path=args.audio_path,
        language=args.language,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_path", type=str, required=True, help="Path to the input audio file")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save the output files")
    parser.add_argument("--language", type=str, default="Mandarin", help="Language of the audio")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run the models on")
    parser.add_argument("--max_merge_duration", type=int, default=60000, help="Maximum merged segment duration in milliseconds")    
    parser.add_argument("--midi_transcribe", type=str, default="True", help="Whether to do MIDI transcription")
    args = parser.parse_args()

    args.midi_transcribe = args.midi_transcribe.lower() == "true"

    main(args)
