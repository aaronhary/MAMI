// `WS /video/{role}`: each message is a 16-byte header <QIHH (t_cap_ns, seq, w, h) + one JPEG.
// The transport is isolated here so WebRTC can replace it later without touching the UI.
import { wsBase } from "../store";

export interface VideoProfile {
  w: number;
  fps: number;
  q: number;
}

export interface VideoFrameInfo {
  bitmap: ImageBitmap;
  seq: number;
  tCapNs: bigint;
  w: number;
  h: number;
}

export class VideoStream {
  private ws: WebSocket | null = null;
  private decoding = false;
  private queued: ArrayBuffer | null = null;
  private stopped = false;
  private times: number[] = [];
  fps = 0;
  lastFrameAt = 0;

  constructor(
    private role: string,
    private profile: VideoProfile,
    private onFrame: (f: VideoFrameInfo) => void,
  ) {
    this.open();
  }

  private open(): void {
    if (this.stopped) return;
    const ws = new WebSocket(`${wsBase()}/video/${encodeURIComponent(this.role)}`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => ws.send(JSON.stringify(this.profile));
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") return;
      if (this.decoding) {
        this.queued = ev.data; // keep only the newest: never build a backlog
        return;
      }
      void this.decode(ev.data);
    };
    ws.onclose = () => {
      if (this.ws === ws && !this.stopped) setTimeout(() => this.open(), 1000);
    };
    this.ws = ws;
  }

  private async decode(buf: ArrayBuffer): Promise<void> {
    this.decoding = true;
    try {
      const dv = new DataView(buf);
      const tCapNs = dv.getBigUint64(0, true);
      const seq = dv.getUint32(8, true);
      const w = dv.getUint16(12, true);
      const h = dv.getUint16(14, true);
      const bitmap = await createImageBitmap(new Blob([buf.slice(16)], { type: "image/jpeg" }));
      const now = performance.now();
      this.times.push(now);
      while (this.times.length && now - this.times[0] > 2000) this.times.shift();
      this.fps = this.times.length > 1 ? ((this.times.length - 1) * 1000) / (now - this.times[0]) : 0;
      this.lastFrameAt = now;
      if (this.stopped) bitmap.close();
      else this.onFrame({ bitmap, seq, tCapNs, w, h });
    } catch {
      /* a corrupt frame: skip */
    } finally {
      this.decoding = false;
      const next = this.queued;
      this.queued = null;
      if (next && !this.stopped) void this.decode(next);
    }
  }

  setProfile(p: Partial<VideoProfile>): void {
    this.profile = { ...this.profile, ...p };
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(this.profile));
  }

  close(): void {
    this.stopped = true;
    this.ws?.close();
    this.ws = null;
  }
}
