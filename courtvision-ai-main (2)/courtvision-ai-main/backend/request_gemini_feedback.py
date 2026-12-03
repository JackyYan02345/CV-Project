"""
Send a source video and prepared coaching prompt to Gemini.

The Gemini response is saved as a text file for the shot report.
Run this script from the courtvision-ai project folder.
"""

import argparse
import json
import os
import time
from pathlib import Path

from google import genai


# This is the model that successfully responded in the previous test.
# You can choose another model using the --model option.
DEFAULT_MODEL = "gemini-3.6-flash"

PROCESSING_TIMEOUT_SECONDS = 600


def parse_arguments():
    """Read the shot, prompt, response, and model settings."""
    parser = argparse.ArgumentParser(
        description="Request personalized Gemini coaching feedback."
    )

    parser.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="Path to the shot_summary.json file.",
    )

    parser.add_argument(
        "--prompt",
        type=Path,
        help=(
            "Optional prompt path. Defaults to "
            "personalized_coaching_prompt.txt beside the summary."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Optional response path. Defaults to "
            "personalized_gemini_feedback.txt beside the summary."
        ),
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Gemini model ID.",
    )

    return parser.parse_args()


def wait_for_video(client, uploaded_file):
    """Wait for the uploaded video to finish processing."""
    start_time = time.monotonic()

    while True:
        state = uploaded_file.state

        if state is not None and state.name == "ACTIVE":
            return uploaded_file

        if state is not None and state.name == "FAILED":
            raise RuntimeError("Google could not process the video.")

        elapsed = time.monotonic() - start_time

        if elapsed > PROCESSING_TIMEOUT_SECONDS:
            raise TimeoutError(
                "Video processing took too long. Try again later."
            )

        print("Waiting for Gemini to process the video...")
        time.sleep(5)

        uploaded_file = client.files.get(name=uploaded_file.name)


def main():
    args = parse_arguments()

    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set in this PowerShell session."
        )

    if not args.summary.is_file():
        raise FileNotFoundError(
            f"Shot summary not found: {args.summary}"
        )

    with args.summary.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    video_path = Path(summary["source_video"])

    if args.prompt is None:
        prompt_path = (
            args.summary.parent / "personalized_coaching_prompt.txt"
        )
    else:
        prompt_path = args.prompt

    if args.output is None:
        output_path = (
            args.summary.parent / "personalized_gemini_feedback.txt"
        )
    else:
        output_path = args.output

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt not found: {prompt_path}")

    if output_path.exists():
        raise FileExistsError(
            f"Feedback already exists: {output_path}\n"
            "Choose a new path with --output."
        )

    prompt = prompt_path.read_text(encoding="utf-8")

    # The Google library reads the key from the environment.
    client = genai.Client()

    uploaded_file = None

    try:
        print(f"Uploading video: {video_path}")

        uploaded_file = client.files.upload(
            file=str(video_path)
        )

        uploaded_file = wait_for_video(client, uploaded_file)

        print(f"Requesting feedback from {args.model}...")

        response = client.models.generate_content(
            model=args.model,
            contents=[
                uploaded_file,
                prompt,
            ],
        )

        feedback = response.text

        if not feedback or not feedback.strip():
            raise RuntimeError(
                "Gemini returned no text feedback."
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Exclusive creation protects any existing response.
        with output_path.open("x", encoding="utf-8") as file:
            file.write(feedback)

        print(f"Saved Gemini feedback: {output_path}")

    finally:
        # Remove the temporary video copy from Google's Files API.
        if uploaded_file is not None and uploaded_file.name:
            try:
                client.files.delete(name=uploaded_file.name)
                print("Deleted the uploaded video copy from Gemini.")
            except Exception as error:
                print(
                    "Could not delete the uploaded video copy. "
                    f"Check the Files API: {error}"
                )


if __name__ == "__main__":
    main()