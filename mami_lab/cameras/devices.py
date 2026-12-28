"""Camera discovery with stable identities.

macOS: AVFoundation `uniqueID` is stable across reboots and replugs into the same port (for UVC devices it
encodes the USB location plus VID/PID). OpenCV's AVFoundation backend numbers devices in the order of their
`uniqueID` (sorted, video + muxed), NOT in AVFoundation's own order: measured on this Mac, AVFoundation
lists the built-in camera first, yet OpenCV index 0 is the USB camera whose uniqueID sorts first.

Other platforms: indices only, with `index:<n>` as the identity (not stable; fine for development).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field


@dataclass
class CameraDevice:
    uid: str
    name: str
    cv_index: int
    model: str = ""
    modes: list[tuple[int, int, float]] = field(default_factory=list)  # (w, h, max fps), largest first

    def supports(self, width: int, height: int) -> bool:
        return not self.modes or any(w == width and h == height for w, h, _ in self.modes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["modes"] = [f"{w}x{h}@{f:.0f}" for w, h, f in self.modes]
        return d


def _avfoundation_devices() -> list[CameraDevice]:
    import AVFoundation as AVF  # pyobjc, macOS only

    devs = list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo))
    devs += list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeMuxed))
    devs.sort(key=lambda d: str(d.uniqueID()))
    out = []
    for i, d in enumerate(devs):
        best: dict[tuple[int, int], float] = {}
        for f in d.formats():
            dims = AVF.CMVideoFormatDescriptionGetDimensions(f.formatDescription())
            fps = max((r.maxFrameRate() for r in f.videoSupportedFrameRateRanges()), default=0.0)
            key = (int(dims.width), int(dims.height))
            best[key] = max(best.get(key, 0.0), float(fps))
        modes = sorted(((w, h, f) for (w, h), f in best.items()), key=lambda m: (-m[0] * m[1], -m[2]))
        out.append(
            CameraDevice(
                uid=str(d.uniqueID()),
                # the same iPhone can also be a camera through the MAMI page (cameras/phone.py): tell them apart
                name=str(d.localizedName()).replace("\xa0", " ")
                + (" · Continuity" if str(d.modelID()).startswith(("iPhone", "iPad")) else ""),
                cv_index=i,
                model=str(d.modelID()),
                modes=modes,
            )
        )
    return out


def _probe_indices(max_index: int = 6) -> list[CameraDevice]:
    import cv2

    out = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            out.append(CameraDevice(uid=f"index:{i}", name=f"camera {i}", cv_index=i))
        cap.release()
    return out


def list_cameras() -> list[CameraDevice]:
    if sys.platform == "darwin":
        try:
            return _avfoundation_devices()
        except ImportError:
            pass
    return _probe_indices()


def safe_id(uid: str) -> str:
    """File-name-safe form of a camera uid (used for intrinsics files)."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in uid)
