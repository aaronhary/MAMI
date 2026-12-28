import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { Pip, Plate, Segmented, type PipKind } from "../components/Hud";
import { roleLabel } from "../labels";
import { lensesOf, pickLens, type Lens } from "./lenses";
import { FrameSender, type PhoneView } from "./sender";
import "./phone.css";

const TAG_OVERLAY: boolean = false; // the tags' outlines and the cubes' names over the picture: off for now
const LENS_KEY = "mami-lab.lens2";

/** The phone is only a camera: its picture, what the bridge tracks in it, and which lens to use. */
export function PhoneCamera() {
  const hasCamera = (navigator as { mediaDevices?: MediaDevices }).mediaDevices != null;
  return hasCamera ? <Viewfinder /> : <GoSecure />;
}

/** Opened over http: browsers give the camera only to https pages. */
function GoSecure() {
  const [url, setUrl] = useState<string | null | undefined>(undefined);
  useEffect(() => {
    fetch("/api/phone")
      .then((r) => r.json())
      .then((j) => setUrl(j.https ?? null))
      .catch(() => setUrl(null));
  }, []);
  // the name in the address bar already works on this phone, so keep it
  const href = url ? `https://${location.hostname}:${new URL(url).port}/` : undefined;
  return (
    <Message title="Phone as a camera">
      {url === null ? (
        <p>The bridge has no https address, and a browser gives a page the camera only over https. See the messages of mami-lab serve on the Mac.</p>
      ) : (
        <>
          <a className={`comic primary${href ? "" : " wait"}`} href={href}>
            Open the camera
          </a>
          <p>
            The browser will warn that the connection is not private, because your Mac made the certificate itself. In Safari tap <b>{navigator.language.startsWith("de") ? "Details einblenden" : "Show Details"}</b>, then the link in the text below it that opens the website.
          </p>
        </>
      )}
    </Message>
  );
}

function Message({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="phonecam message">
      <Plate caption={title} primary>
        {children}
      </Plate>
    </div>
  );
}

function explain(e: unknown): string {
  const name = (e as DOMException)?.name;
  if (name === "NotAllowedError") return "The camera is blocked for this page. Allow it: in Safari tap the button left of the address, Website Settings, Camera, Allow.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "This device has no camera that the browser can use.";
  if (name === "NotReadableError" || name === "AbortError") return "Another app or device is using the camera (the Mac's Continuity Camera too). Close it and try again.";
  return String((e as Error)?.message ?? e);
}

const stopStream = (v: HTMLVideoElement) => {
  for (const t of (v.srcObject as MediaStream | null)?.getTracks() ?? []) t.stop();
  v.srcObject = null;
};

function Viewfinder() {
  const video = useRef<HTMLVideoElement>(null);
  const sender = useRef<FrameSender | null>(null);
  const opening = useRef(0); // the newest attempt wins
  const [lenses, setLenses] = useState<Lens[]>([]);
  const [lens, setLens] = useState<Lens | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<PhoneView | null>(null);
  const [offline, setOffline] = useState(false);
  const [size, setSize] = useState<[number, number]>([16, 9]);

  const open = useCallback(async (slug: string | null) => {
    const me = ++opening.current;
    const v = video.current!;
    const size = { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } };
    const get = async (which: MediaTrackConstraints) => {
      stopStream(v); // iOS runs one camera at a time
      const s = await navigator.mediaDevices.getUserMedia({ video: { ...size, ...which }, audio: false });
      if (me !== opening.current) {
        for (const t of s.getTracks()) t.stop();
        return null;
      }
      return s;
    };
    if (sender.current) sender.current.lens = null;
    setError(null);
    // iOS keeps a page waiting while the camera is held elsewhere (the Mac's Continuity Camera, a video call)
    const stuck = window.setTimeout(() => {
      if (me === opening.current && !v.srcObject)
        setError("The camera does not start: another device or app holds it. On the Mac, the main camera must not be this iPhone's Continuity camera (in MAMI Lab's setup choose another one), then reload this page.");
    }, 8000);
    try {
      // the browser names the cameras only once one of them was allowed
      let list = lensesOf(await navigator.mediaDevices.enumerateDevices().then((d) => d.filter((x) => x.label)));
      let stream: MediaStream | null = null;
      if (!list.length) {
        stream = await get({ facingMode: { ideal: "environment" } });
        if (!stream) return;
        list = lensesOf(await navigator.mediaDevices.enumerateDevices());
      }
      const pick = pickLens(list, slug);
      if (pick && stream?.getVideoTracks()[0].getSettings().deviceId !== pick.deviceId) stream = await get({ deviceId: { exact: pick.deviceId } });
      if (!stream || !pick || me !== opening.current) return;
      v.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => me === opening.current && setError("The camera was stopped.");
      await v.play();
      setLenses(list);
      setLens(pick);
      setError(null); // it may have come late, after the note that it does not start
      if (sender.current) sender.current.lens = pick;
    } catch (e) {
      if (me === opening.current) setError(explain(e));
    } finally {
      clearTimeout(stuck);
    }
  }, []);

  useEffect(() => {
    const v = video.current!;
    const s = (sender.current = new FrameSender(v, (x) => {
      setOffline(x == null);
      if (x) setView(x);
    }));
    void open(localStorage.getItem(LENS_KEY));
    return () => {
      opening.current++;
      s.close();
      stopStream(v);
    };
  }, [open]);

  // Keep the screen on. In the background the phone stops the camera: start it again on return.
  useEffect(() => {
    let lock: { release(): Promise<void> } | null = null;
    let gone = false;
    const awake = async () => {
      try {
        const l = await navigator.wakeLock?.request("screen");
        if (gone) void l?.release();
        else lock = l ?? null;
      } catch {
        /* low power mode */
      }
    };
    const back = () => {
      if (document.visibilityState !== "visible") return;
      void awake();
      const t = (video.current?.srcObject as MediaStream | null)?.getVideoTracks()[0];
      if (!t || t.readyState === "ended") void open(localStorage.getItem(LENS_KEY));
      else void video.current?.play().catch(() => {});
    };
    void awake();
    document.addEventListener("visibilitychange", back);
    return () => {
      gone = true;
      document.removeEventListener("visibilitychange", back);
      void lock?.release();
    };
  }, [open]);

  const choose = (slug: string) => {
    if (slug === lens?.slug) return;
    localStorage.setItem(LENS_KEY, slug);
    void open(slug);
  };
  const locked = view?.locked ?? null;
  return (
    <div className="phonecam">
      <video
        ref={video}
        playsInline
        muted
        autoPlay
        onResize={(e) => {
          const v = e.currentTarget;
          if (v.videoWidth) setSize([v.videoWidth, v.videoHeight]);
        }}
      />
      {TAG_OVERLAY && view && !offline && !error && <Overlay view={view} w={size[0]} h={size[1]} />}
      <div className="top">
        <div className="chips">
          {offline ? (
            <Chip kind="bad">No connection to the Mac</Chip>
          ) : (
            view?.role && (
              <Chip>
                {roleLabel(view.role, view.single)} <small>{view.fps.toFixed(0)} fps</small>
              </Chip>
            )
          )}
          {view?.recording && !offline && (
            <Chip>
              <span className="recdot" /> Rec
            </Chip>
          )}
        </div>
        <div className="chips">{!offline && view && <Tracking view={view} />}</div>
      </div>
      {error ? (
        <Plate caption="No camera" halt className="center">
          <p>{error}</p>
          <button className="comic primary" onClick={() => void open(localStorage.getItem(LENS_KEY))}>
            Try again
          </button>
        </Plate>
      ) : (
        view &&
        !view.role &&
        !offline && (
          <Plate caption="Connected" primary className="center">
            <p>Choose this phone as a camera on the Mac: Setup, Cameras.</p>
          </Plate>
        )
      )}
      <div className="bottom">
        {locked && <div className="why">{locked}</div>}
        {lenses.length > 1 && lens && <Segmented className="lenses" value={lens.slug} onChange={choose} options={lenses.map((l) => ({ value: l.slug, label: l.label, disabled: locked != null && l.slug !== lens.slug }))} />}
      </div>
    </div>
  );
}

function Chip({ kind, children }: { kind?: "bad"; children: ReactNode }) {
  return <span className={`chip${kind ? ` ${kind}` : ""}`}>{children}</span>;
}

const PIP: Record<string, PipKind> = { tracked: "ok", stale: "warn", lost: "bad" };

function Tracking({ view }: { view: PhoneView }) {
  return (
    <>
      {Object.entries(view.track).map(([name, s]) => (
        <Chip key={name}>
          <Pip kind={PIP[s] ?? "off"} /> {name}
          {name === "jaw" && view.aperture_m != null && ` ${(view.aperture_m * 1000).toFixed(0)} mm`}
        </Chip>
      ))}
    </>
  );
}

/** The tags that were found, and the name of the cube they belong to. Scaled like the video (object-fit: contain). */
function Overlay({ view, w, h }: { view: PhoneView; w: number; h: number }) {
  // the bridge gets an upright picture turned to the left (FrameSender.draw)
  const at = (x: number, y: number): [number, number] => (h > w ? [(1 - y) * w, x * h] : [x * w, y * h]);
  const u = Math.max(w, h) / 100;
  return (
    <svg className="overlay" viewBox={`0 0 ${w} ${h}`}>
      {view.tags.map((t, i) => (
        <polygon key={i} points={[1, 3, 5, 7].map((k) => at(t[k], t[k + 1]).join(",")).join(" ")} strokeWidth={u * 0.35} />
      ))}
      {Object.entries(view.names).map(([name, [x0, y0, x1, y1]]) => {
        const [a, b] = [at(x0, y0), at(x1, y1)];
        const top = Math.min(a[1], b[1]) - u * 2.4; // above the tags, below them at the upper edge of the picture
        return (
          <text key={name} x={(a[0] + b[0]) / 2} y={top > u * 2 ? top : Math.max(a[1], b[1]) + u * 2.4} fontSize={u * 2.6} strokeWidth={u * 0.5}>
            {name}
          </text>
        );
      })}
    </svg>
  );
}
