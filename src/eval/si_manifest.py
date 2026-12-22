"""Export local Speak & Improve Train Part 1 audio and annotation joins."""

import argparse
import json
from pathlib import Path

from src.eval.si_baseline import load_corpus_paths, load_train_clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root, train = load_corpus_paths(args.data_root)
    clips, scores, counts = load_train_clips(args.data_root)
    if not clips:
        parser.error("No annotated Train Part 1 clips matched the local audio and scores.")

    annotations = json.loads((root / train["disfluent"]).read_text(encoding="utf-8"))
    transcripts = {entry["File-id"]: entry["Transcript"] for entry in annotations["files"]}
    destination = Path(__file__).resolve().parents[2] / "outputs" / "si_manifest" / "train_p1.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for submission, audio in clips:
            transcript = transcripts[audio.stem]
            row = {
                "clip_id": audio.stem,
                "submission_id": submission,
                "audio_path": str(audio),
                "si_holistic_part1_score": scores[submission],
                "transcript_tokens": transcript,
                "pronunciation_token_indices": [
                    i for i, token in enumerate(transcript)
                    if "word" in token and "pronunciation" in token.get("marks", ())
                ],
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    print(f"{destination}\n{json.dumps(counts, indent=2)}")


if __name__ == "__main__":
    main()
