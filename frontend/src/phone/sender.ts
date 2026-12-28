// Sends the camera's pictures to the bridge, one request each, and hands back what the bridge sees in them.
// Never more than two on their way: on a slow network pictures are skipped instead of arriving late.

export interface PhoneView {
  role: string | null; // what this phone is used as, null: not chosen yet
  single?: boolean; // one arm, one MAMI: no left and right
  want: [number, number, number]; // width, height, pictures per second
  fps: number; // as they arrive
  locked: string | null; // why the lens may not change now
  recording: boolean;
  tags: number[][]; // [id, x0, y0, ... x3, y3], 0..1 in the picture that was sent
  names: Record<string, [number, number, number, number]>; // x0 y0 x1 y1 around the tags of a MAMI or cube
  track: Record<string, "tracked" | "stale" | "lost">;
  aperture_m?: number | null;
}

const MAX_ON_WAY = 2;
const QUALITY = 0.8;

/** This phone's name for the bridge: a role stays with the phone after a reload. */
function phoneId(): string {
  const KEY = "mami-lab.phone";
  let id = localStorage.getItem(KEY);
  if (!id) {
    id = [...crypto.getRandomValues(new Uint8Array(6))].map((b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem(KEY, id);
  }
  return id;
}

/** Difference between the bridge's clock and performance.now(), from the fastest of the last few round trips. */
class Clock {
  private samples: { rtt: number; offset: number }[] = [];
  private timer: number;
  constructor() {
    void this.sample();
    this.timer = window.setInterval(() => void this.sample(), 2000);
  }
  private async sample(): Promise<void> {
    try {
      const t0 = performance.now();
      const r = await fetch("/api/phone", { cache: "no-store" });
      const t1 = performance.now(); // when the answer's head is here
      const { t_ms } = await r.json();
      this.samples = [...this.samples.slice(-9), { rtt: t1 - t0, offset: t_ms - (t0 + t1) / 2 }];
    } catch {
      /* offline: the pictures fail too, and that is shown */
    }
  }
  /** performance.now() time -> the bridge's clock in ms. */
  toBridge(t: number): number | null {
    if (!this.samples.length) return null;
    return t + this.samples.reduce((a, b) => (b.rtt < a.rtt ? b : a)).offset;
  }
  close(): void {
    clearInterval(this.timer);
  }
}

export class FrameSender {
  private canvas = document.createElement("canvas");
  private clock = new Clock();
  private phone = phoneId();
  private seq = Date.now(); // goes on counting up after a reload
  private shown = 0; // sequence number of the newest answer
  private onWay = 0;
  private lastSent = 0;
  private pauseUntil = 0;
  private want: [number, number, number] = [1280, 720, 10];
  private stopped = false;
  private handle = 0;
  lens: { slug: string; label: string } | null = null; // null: nothing is sent (no camera, or it is changing)

  constructor(
    private video: HTMLVideoElement,
    private onView: (v: PhoneView | null) => void, // null: the bridge does not answer
  ) {
    this.next();
  }

  private next(): void {
    if (this.stopped) return;
    if ("requestVideoFrameCallback" in this.video) this.handle = this.video.requestVideoFrameCallback((now, meta) => this.frame(now, meta.captureTime));
    else this.handle = window.setTimeout(() => this.frame(performance.now()), 33);
  }

  private frame(now: number, captured?: number): void {
    this.next();
    const v = this.video;
    if (!this.lens || !v.videoWidth || this.onWay >= MAX_ON_WAY || now < this.pauseUntil) return;
    if (now - this.lastSent < 1000 / this.want[2] - 6) return; // 6 ms: the camera's own jitter
    this.lastSent = now;
    const t = captured != null && captured > now - 1000 && captured <= now ? captured : now;
    void this.send(t);
  }

  /**
   * The picture is always sent lying down, the way the sensor sees it: held upright, the browser turns it, and a
   * turned picture would not fit the lens calibration. `upright` maps the answer back to what is on the screen.
   */
  private draw(): void {
    const v = this.video;
    const upright = v.videoHeight > v.videoWidth;
    const [long, short] = upright ? [v.videoHeight, v.videoWidth] : [v.videoWidth, v.videoHeight];
    const k = Math.min(1, this.want[0] / long);
    const [w, h] = [Math.round(long * k), Math.round(short * k)];
    const c = this.canvas;
    if (c.width !== w || c.height !== h) [c.width, c.height] = [w, h];
    const ctx = c.getContext("2d", { alpha: false })!;
    if (upright) {
      ctx.setTransform(0, -1, 1, 0, 0, h); // a quarter turn to the left
      ctx.drawImage(v, 0, 0, h, w);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    } else ctx.drawImage(v, 0, 0, w, h);
  }

  private async send(captured: number): Promise<void> {
    const lens = this.lens!;
    const seq = ++this.seq;
    this.onWay++;
    try {
      this.draw();
      const blob = await new Promise<Blob | null>((ok) => this.canvas.toBlob(ok, "image/jpeg", QUALITY));
      if (!blob || this.lens !== lens) return;
      const q = new URLSearchParams({ phone: this.phone, lens: lens.slug, label: lens.label, seq: String(seq) });
      const t = this.clock.toBridge(captured);
      if (t != null) q.set("t_ms", t.toFixed(3));
      const r = await fetch(`/api/phone/frame?${q}`, { method: "POST", body: blob, headers: { "Content-Type": "image/jpeg" }, signal: AbortSignal.timeout(4000) });
      if (!r.ok) throw new Error(String(r.status));
      const view = (await r.json()) as PhoneView;
      if (this.stopped || seq < this.shown) return;
      this.shown = seq;
      this.want = view.want;
      this.onView(view);
    } catch {
      this.pauseUntil = performance.now() + 700;
      if (!this.stopped) this.onView(null);
    } finally {
      this.onWay--;
    }
  }

  close(): void {
    this.stopped = true;
    this.clock.close();
    if ("cancelVideoFrameCallback" in this.video) this.video.cancelVideoFrameCallback(this.handle);
    else clearTimeout(this.handle);
  }
}
