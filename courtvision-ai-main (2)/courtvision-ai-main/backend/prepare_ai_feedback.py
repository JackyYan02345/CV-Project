"""
Prepare a short, personalized tennis-coaching prompt.

The script reads one saved shot summary and its tracking data.
It prepares a prompt for Gemini but does not contact the API.
"""

import argparse
import json
from pathlib import Path

import movement_facts


def parse_arguments():
    """Read the shot summary, output path, and optional player age."""
    parser = argparse.ArgumentParser(
        description="Prepare a personalized coaching prompt."
    )

    parser.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="Path to a shot_summary.json file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional path for the prompt. By default, save it "
            "beside the shot summary."
        ),
    )

    parser.add_argument(
        "--age",
        type=int,
        help="Optional player age, used to adjust the language.",
    )

    args = parser.parse_args()

    if args.age is not None and not 1 <= args.age <= 120:
        parser.error("--age must be between 1 and 120.")

    return args


def load_summary(path):
    """Read and validate the saved shot summary."""
    if not path.is_file():
        raise FileNotFoundError(f"Shot summary not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    required_keys = [
        "source_video",
        "tracking_data",
        "event_anchors",
        "quality",
        "player_positions",
        "ankle_movement_phases",
        "limitations",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in summary
    ]

    if missing_keys:
        raise ValueError(
            f"The shot summary is missing: {missing_keys}"
        )

    return summary


def main():
    args = parse_arguments()
    summary = load_summary(args.summary)

    positions = summary["player_positions"]

    start_seconds = positions["start"]["time_seconds"]
    end_seconds = positions["after_contact"]["time_seconds"]

    # Recalculate the facts from this shot's saved tracking data.
    # The AI receives these as supporting evidence.
    calculated_facts = movement_facts.build_facts(summary)

    evidence = {
        "event_anchors": summary["event_anchors"],
        "data_availability": summary["quality"],
        "player_position_estimates": positions,
        "calculated_position_facts": calculated_facts,
        "ankle_movement_phases": summary[
            "ankle_movement_phases"
        ],
        "limitations": summary["limitations"],
    }

    evidence_text = json.dumps(
        evidence,
        indent=2,
        allow_nan=False,
    )

    if args.age is None:
        audience = (
            "Use clear, encouraging language that a young player "
            "could understand."
        )
    else:
        audience = (
            f"The player is {args.age} years old. "
            "Choose language appropriate for that age."
        )

    prompt = f"""You are helping a tennis player improve their footwork.

Watch the near player, the player closest to the camera, in the
attached video from approximately {start_seconds:.2f} seconds to
{end_seconds:.2f} seconds.

Use the tracking evidence below to help interpret what happens.
The measurements are approximate. Bounce and contact frames are
review anchors and may not mark the exact event.

{audience}

Give the player brief, natural coaching feedback in this format:

Try this:
Give one specific, practical action the player can try.

Why:
Give one short reason connected to something the player actually
did in this video. Explain how the action could help in that
situation.

Keep the total response to approximately 50 words or fewer.
Speak directly to the player. Avoid technical terms unless they are
easy to understand. Do not include timestamps, frame numbers, or
precise distances in the player-facing answer.

Only suggest a correction when the video and available evidence
reasonably support it. Do not claim that a foot was planted, that
the player was too close to the ball, or that a step caused a
particular result unless you can see enough to support that claim.

Projected ankle positions and separation do not establish exact
foot-ground contact. A missing measurement means unavailable,
not zero. Do not infer tactical intent or shot quality from
tracking numbers alone.

A correction is not required. If no specific footwork issue is
clearly supported, say so briefly and suggest reviewing more footage
before drawing conclusions. Do not invent a problem to provide advice.

A single shot cannot establish a recurring habit. If the evidence is
too unclear, say briefly that more footage is needed.

TRACKING EVIDENCE:

{evidence_text}
"""

    if args.output is None:
        output_path = (
            args.summary.parent / "personalized_coaching_prompt.txt"
        )
    else:
        output_path = args.output

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Protect existing prompts from being silently overwritten.
    with output_path.open("x", encoding="utf-8") as file:
        file.write(prompt)

    print(f"Source video: {summary['source_video']}")
    print(
        f"Review interval: "
        f"{start_seconds:.2f}–{end_seconds:.2f} seconds"
    )
    print(f"Saved coaching prompt: {output_path}")


if __name__ == "__main__":
    main()