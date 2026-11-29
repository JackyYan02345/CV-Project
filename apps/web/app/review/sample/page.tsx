import Image from "next/image";
import Link from "next/link";
import detections from "./player_positions_in_meters.json";

export const metadata = { title: "Rally opening | CourtVision AI" };

// foot_pixel uses the original image dimensions, including when the preview is scaled.
const frameWidth = 1920;
const frameHeight = 1080;
const sampleFolder = "/samples/rally-opening";

export default function SampleReviewPage() {
  return (
    <main className="mx-auto max-w-[90rem] px-6 py-10 lg:px-10">
      <Link href="/dashboard" className="text-sm text-lime-300 hover:underline">← Back to dashboard</Link>
      <header className="my-7">
        <p className="text-sm text-slate-300">Sample review</p>
        <h1 className="mt-1 text-4xl font-semibold tracking-tight text-white">Rally opening</h1>
      </header>
      <div className="grid items-start gap-8 lg:grid-cols-[2fr_1fr]">
        <section aria-label="Rally playback">
          <video
            controls
            playsInline
            preload="metadata"
            poster={sampleFolder + "/opening.jpg"}
            src={sampleFolder + "/replay.webm"}
            aria-label="First six seconds of the sample rally, without audio"
            className="aspect-video w-full rounded-xl bg-black"
          />
          <details className="mt-5 border-y border-white/15 py-4">
            <summary className="cursor-pointer font-semibold text-lime-300">Inspect player positions on the opening frame</summary>
            <figure className="mt-4">
              <div className="relative">
                <Image src={sampleFolder + "/opening.jpg"} width={frameWidth} height={frameHeight}
                  sizes="(min-width: 1024px) 62vw, 95vw" alt="Opening frame with numbered dots at the detected foot positions"
                  className="h-auto w-full rounded-xl" />
                {detections.map(({ person_number, foot_pixel: [x, y] }) => (
                  <span key={person_number} aria-hidden="true"
                    className="absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-black bg-lime-300"
                    style={{ left: (100 * x / frameWidth) + "%", top: (100 * y / frameHeight) + "%" }}>
                    <span className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded bg-slate-950 px-1.5 text-xs font-bold text-white">{person_number}</span>
                  </span>
                ))}
              </div>
              <figcaption className="mt-3 text-sm text-slate-300">Each dot marks the bottom center of a person’s detection box.</figcaption>
            </figure>
          </details>
        </section>
        <section aria-labelledby="detections-title" className="border-t border-white/15 pt-4">
          <h2 id="detections-title" className="text-xl font-semibold text-white">Opening frame detections</h2>
          <p className="mt-2 text-sm leading-6 text-slate-300">Positions are measured in pixels from the top left of the original image.</p>
          <ul className="mt-5 divide-y divide-white/15">
            {detections.map(({ person_number, confidence, foot_pixel: [x, y] }) => (
              <li key={person_number} className="py-3">
                <h3 className="font-semibold">Person {person_number}</h3>
                <p className="font-mono tabular-nums text-lime-300">x {x.toFixed(1)} · y {y.toFixed(1)} px</p>
                <p className="mt-1 text-sm text-slate-300">Detection confidence {(confidence * 100).toFixed(1)}%</p>
              </li>
            ))}
          </ul>
          <p className="mt-5 text-sm leading-6 text-slate-300"><strong>Position at contact</strong> · Unavailable. This sample contains detections for the opening frame only.</p>
        </section>
      </div>
    </main>
  );
}
