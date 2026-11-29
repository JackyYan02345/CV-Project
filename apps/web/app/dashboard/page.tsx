import Link from "next/link";
import Image from "next/image";

export default function DashboardPage() {
  return (
    <main className="mx-auto min-h-[75vh] max-w-[90rem] px-6 py-12 sm:py-16 lg:px-10">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-lime-300">Your workspace</p>
          <h1 className="mt-3 text-4xl font-semibold tracking-tight text-white">Match dashboard</h1>
          <p className="mt-3 max-w-xl text-slate-300">Open a rally to review the footage and its tracking results.</p>
        </div>
        <Link href="/upload" className="rounded-xl bg-lime-300 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-lime-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-lime-300">+ Add a video</Link>
      </div>

      <section className="mt-10 grid items-center gap-6 border-y border-white/15 py-7 md:grid-cols-2 lg:gap-12" aria-labelledby="sample-title">
        <Image src="/samples/rally-opening/opening.jpg" alt="Opening frame of the sample tennis rally" width={1920} height={1080} sizes="(min-width: 768px) 45vw, 95vw" className="h-auto w-full rounded-xl" />
        <div>
          <p className="text-sm text-lime-300">Sample review</p>
          <h2 id="sample-title" className="mt-2 text-3xl font-semibold text-white">Rally opening</h2>
          <p className="mt-3 max-w-md leading-7 text-slate-300">Play the first six seconds and see where the tracker detected players on the opening frame.</p>
          <Link href="/review/sample" className="mt-5 inline-flex rounded-lg bg-lime-300 px-4 py-3 font-semibold text-slate-950 hover:bg-lime-200">View sample review <span className="ml-2" aria-hidden="true">→</span></Link>
        </div>
      </section>
      <p className="mt-5 text-xs text-slate-500">Analysis features are being developed. Uploaded videos are not yet listed as completed match reviews.</p>
    </main>
  );
}
