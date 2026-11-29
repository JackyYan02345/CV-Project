"""
Create a local HTML report for one analyzed tennis shot.

The report keeps calculated tracking facts, optional AI feedback,
and limitations in separate sections.

This script reads existing files. It does not run tracking models
or send information to an AI service.
"""

import argparse
import html
import json
from pathlib import Path

import movement_facts


def parse_arguments():
    """Read the paths provided on the command line."""
    parser = argparse.ArgumentParser(
        description="Create a local report for one analyzed shot."
    )

    parser.add_argument(
        "--summary",
        type=Path,
        required=True,
        help="Path to the shot_summary.json file.",
    )

    parser.add_argument(
        "--ai-feedback",
        type=Path,
        help="Optional text file containing AI-generated feedback.",
    )

    return parser.parse_args()


def escape(value):
    """Make text safe to display in an HTML page."""
    return html.escape(str(value))


def read_json(path):
    """Read one JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def fact_row(anchor_name, fact):
    """Create one table row for a reviewed frame."""
    baseline = fact["baseline_statement"]
    center = fact["center_statement"]
    separation = fact["ankle_separation_statement"]

    return f"""
        <tr>
            <td>{escape(anchor_name.replace("_", " "))}</td>
            <td>{escape(fact["frame"])}</td>
            <td>{escape(baseline or "Unavailable")}</td>
            <td>{escape(center or "Unavailable")}</td>
            <td>{escape(separation or "Unavailable")}</td>
        </tr>
    """


def main():
    args = parse_arguments()
    summary = read_json(args.summary)

    # Calculate facts from the per-frame data associated with this shot.
    facts = movement_facts.build_facts(summary)

    table_rows = "".join(
        fact_row(anchor_name, fact)
        for anchor_name, fact in facts.items()
    )

    quality = summary["quality"]

    limitations = "".join(
        f"<li>{escape(item)}</li>"
        for item in summary["limitations"]
    )

    if args.ai_feedback is not None:
        if not args.ai_feedback.is_file():
            raise FileNotFoundError(
                f"AI feedback file not found: {args.ai_feedback}"
            )

        ai_text = args.ai_feedback.read_text(encoding="utf-8")
    else:
        ai_text = (
            "No AI feedback was supplied for this report."
        )

    report = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>CourtVision Shot Report</title>

    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 40px auto;
            padding: 0 20px;
            color: #18212b;
            background: #f4f7fa;
            line-height: 1.5;
        }}

        h1, h2 {{
            color: #123b5d;
        }}

        section {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
        }}

        .table-container {{
            overflow-x: auto;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
        }}

        th, td {{
            border: 1px solid #d8e0e8;
            padding: 10px;
            text-align: left;
            vertical-align: top;
        }}

        th {{
            background: #e9f1f7;
        }}

        .ai-feedback {{
            white-space: pre-wrap;
        }}
    </style>
</head>

<body>
    <h1>CourtVision Shot Report</h1>
    <p>Source video: {escape(summary["source_video"])}</p>

    <section>
        <h2>Measured estimates</h2>
        <p>
            These values describe projected ankle positions at selected
            review frames. Bounce and contact frames are approximate anchors.
        </p>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Review anchor</th>
                        <th>Frame</th>
                        <th>Near baseline</th>
                        <th>Court center</th>
                        <th>Ankle separation</th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
        </div>
    </section>

    <section>
        <h2>Data availability</h2>
        <ul>
            <li>
                Frames processed:
                {escape(quality["frames_processed"])}
            </li>
            <li>
                Frames without a selected player:
                {escape(quality["frames_without_selected_player"])}
            </li>
            <li>
                Frames without a court mapping:
                {escape(quality["frames_without_court_mapping"])}
            </li>
            <li>
                Frames without both ankle positions:
                {escape(quality["frames_without_both_ankle_positions"])}
            </li>
        </ul>
        <p>
            Availability counts do not confirm detection accuracy or
            player identity. Review the annotated video as well.
        </p>
    </section>

    <section>
        <h2>AI interpretation — review required</h2>
        <p>
            This section contains the supplied AI response. Its claims
            have not been automatically checked against the video.
        </p>
        <div class="ai-feedback">{escape(ai_text)}</div>
    </section>

    <section>
        <h2>Limitations</h2>
        <ul>
            {limitations}
            <li>
                Projected ankle separation does not establish whether
                either foot is planted.
            </li>
        </ul>
    </section>
</body>
</html>
"""
    
    output_name = (
        "shot_report_with_ai.html"
        if args.ai_feedback is not None
        else "shot_report.html"
    )

    output_path = args.summary.parent / output_name

    with output_path.open("x", encoding="utf-8") as file:
        file.write(report)

    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()