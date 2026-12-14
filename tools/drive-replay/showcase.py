"""Cut a showcase clip from a recorded drive, with what the phone's model said overlaid.

    python showcase.py <drive folder> <start s> <length s> <out.mp4> [--device "iPhone 16 Pro Max"]

Start and length are in seconds of drive.mov. The overlay shows, as the phone logged them:
the spoken direction, the latest heads-up look (spoken, or why it was not), and the Shadow
driver's reasoning with its sync check, plus speed from track.jsonl.

Anonymised: street names, place names and addresses are removed from directions ("In 300
meters, turn right onto Main St" becomes "In 300 meters, turn right"), no coordinates or
wall-clock times are drawn, the video's metadata (creation time, location) and audio are
dropped. Pick a stretch away from the start and the end of the drive so the picture does
not show either.
"""
import argparse
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow_lib import ts  # noqa: E402

W, H, FPS = 1280, 720, 30


def anonymise(text):
    """A direction without street names, places or addresses."""
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"^Starting route to [^.]*\.\s*", "", t)
    t = re.sub(r"You have arrived at .*", "You have arrived", t)
    t = re.sub(r"\s+(onto|on|to|toward|towards|at)\s+[^,.]*", "", t)
    t = re.sub(r"Drive to .*", "", t)
    return t.strip()


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)


F_TITLE, F_BODY, F_SMALL, F_BIG = font(24, True), font(24), font(18), font(34, True)
F_SMALL_BODY = font(21)


def look_line(e):
    """(colour, headline, detail) for a heads-up look."""
    text = (e.get("text") or "").strip()
    outcome = e.get("outcome")
    yes = e.get("checkYes")
    if outcome == "spoken":
        detail = f"check: yes {yes:.2f}" if yes is not None else ""
        if e.get("latency"):
            detail += f" · spoken {e['latency']:.1f} s after the frame"
        return (80, 200, 120), f"Spoken: “{text}”", detail
    if outcome == "unconfirmed":
        why = f"second look says no (yes {yes:.2f})" if yes is not None else "names nothing on the road"
        return (170, 170, 170), f"Model: “{text}”", f"not spoken: {why}"
    if outcome == "command":
        return (170, 170, 170), f"Model: “{text}”", "not spoken: sounds like a command"
    if outcome == "lightColour":
        return (170, 170, 170), f"Model: “{text}”", "not spoken: light colours are not trusted"
    if outcome in ("nothing", None):
        return (140, 140, 140), "Nothing to report", ""
    return (170, 170, 170), f"Model: “{text}”", f"not spoken ({outcome})"


def shadow_text(text):
    t = (text or "").strip()
    if t.startswith("<N"):
        return "Carry on as normal"
    return t


def panel(draw, box, title, colour, lines, small):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, 14, fill=(0, 0, 0, 150))
    draw.text((x0 + 18, y0 + 12), title, font=F_SMALL, fill=(200, 200, 200))
    y = y0 + 40
    for line in lines:
        draw.text((x0 + 18, y), line, font=F_BODY, fill=colour)
        y += 30
    if small:
        draw.text((x0 + 18, y + 2), small, font=F_SMALL, fill=(190, 190, 190))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drive")
    ap.add_argument("start", type=float)
    ap.add_argument("length", type=float)
    ap.add_argument("out")
    ap.add_argument("--device", default="iPhone 16 Pro Max")
    ap.add_argument("--ignore-rotation", action="store_true",
                    help="play the frames as stored: for drives recorded before the app restarted "
                         "the file when the phone turned, whose video plays back sideways")
    ap.add_argument("--scene", help="describe.py output: a Scene panel with the model's "
                    "description, labelled as run afterwards on the Mac")
    args = ap.parse_args()
    scenes = []
    if args.scene:
        scenes = [json.loads(l) for l in open(args.scene) if l.strip()]
    drive = Path(args.drive)

    entries = [json.loads(l) for l in open(drive / "log.jsonl") if l.strip()]
    v0 = ts([e for e in entries if e["kind"] == "video"][-1]["time"])
    for e in entries:
        e["vt"] = ts(e["time"]) - v0
    track = []
    if (drive / "track.jsonl").exists():
        track = [json.loads(l) for l in open(drive / "track.jsonl") if l.strip()]
        for p in track:
            p["vt"] = ts(p["time"]) - v0

    def latest(kind, t, within=None):
        found = None
        for e in entries:
            if e["kind"] == kind and e["vt"] <= t and anonymise(e.get("text")) != "":
                found = e
        if found and within is not None and t - found["vt"] > within:
            return None
        return found

    def speed(t):
        best = None
        for p in track:
            if p["vt"] <= t:
                best = p
        return None if best is None or best.get("speed") is None else max(0.0, best["speed"])

    decode = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + (["-noautorotate"] if args.ignore_rotation else []) + ["-ss", str(args.start), "-t", str(args.length), "-i",
         str(drive / "drive.mov"), "-vf", f"scale={W}:{H},fps={FPS}", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    encode = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-an", "-map_metadata", "-1", "-c:v", "libx264", "-crf", "22",
         "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE)

    frame_bytes = W * H * 3
    index = 0
    while True:
        raw = decode.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        t = args.start + index / FPS
        clip_t = index / FPS
        image = Image.frombytes("RGB", (W, H), raw).convert("RGBA")
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        # Top bar: what this is, clip clock, speed.
        d.rectangle((0, 0, W, 46), fill=(0, 0, 0, 170))
        d.text((16, 11), f"Alpamayo 2 Edge, on device ({args.device})", font=F_TITLE,
               fill=(255, 255, 255))
        mph = speed(t)
        right = f"{int(clip_t) // 60}:{int(clip_t) % 60:02d}"
        if mph is not None:
            right = f"{mph * 2.23694:4.0f} mph   " + right
        d.text((W - 16, 11), right, font=F_TITLE, fill=(255, 255, 255), anchor="ra")

        # Direction (anonymised), shown for 12 s after it is spoken.
        direction = latest("direction", t, within=12)
        if direction:
            text = anonymise(direction["text"])
            d.rounded_rectangle((16, 60, 16 + 24 + d.textlength(text, font=F_BIG), 112), 12,
                                fill=(30, 90, 200, 210))
            d.text((28, 67), text, font=F_BIG, fill=(255, 255, 255))

        # Heads-up: the latest look, highlighted for 6 s when spoken.
        look = latest("look", t, within=14)
        if look:
            colour, headline, detail = look_line(look)
            if look.get("outcome") == "spoken" and t - look["vt"] > 6:
                colour = (150, 200, 160)
            lines = textwrap.wrap(headline, 52)[:2]
            panel(d, (16, H - 186, 636, H - 42), "HEADS-UP (spoken aloud when the second look agrees)",
                  colour, lines, detail)

        # Shadow driver: advice only.
        shadow = latest("shadow", t, within=16)
        if shadow:
            lines = textwrap.wrap(shadow_text(shadow["text"]), 48)[:2]
            sync = shadow.get("sync") or ""
            sync = "" if sync.startswith("nothing unusual") else sync
            colour = (170, 170, 170) if shadow.get("unsure") else (255, 220, 120)
            label = "SHADOW DRIVER (advice only, never spoken)" + ("  · unsure" if shadow.get("unsure") else "")
            panel(d, (W - 600, H - 186, W - 16, H - 42), label, colour, lines,
                  ("direction check: " + sync) if sync else "")

        # Scene: the model's description, run afterwards on the Mac with the phone's weights.
        scene = None
        for row in scenes:
            if row["t"] <= t:
                scene = row
        if scene and scene["text"]:
            words = " ".join(scene["text"].split())
            sentences = re.split(r"(?<=[.!?])\s+", words)
            text = " ".join(sentences[:2])
            lines = textwrap.wrap(text, 62)[:4]
            box_h = 44 + 26 * len(lines)
            d.rounded_rectangle((W - 640, 60, W - 16, 60 + box_h), 14, fill=(0, 0, 0, 150))
            d.text((W - 622, 70), "SCENE (same model and weights, run on the Mac afterwards)",
                   font=F_SMALL, fill=(200, 200, 200))
            y = 98
            for line in lines:
                d.text((W - 622, y), line, font=F_SMALL_BODY, fill=(150, 210, 255))
                y += 26

        # Footer.
        d.rectangle((0, H - 34, W, H), fill=(0, 0, 0, 170))
        d.text((16, H - 28), "Research demo. Not a driving aid: the driver drives.",
               font=F_SMALL, fill=(210, 210, 210))
        d.text((W - 16, H - 28), "vision on the Neural Engine, language model on the GPU",
               font=F_SMALL, fill=(210, 210, 210), anchor="ra")

        encode.stdin.write(Image.alpha_composite(image, layer).convert("RGB").tobytes())
        index += 1
    encode.stdin.close()
    encode.wait()
    decode.wait()
    print(f"wrote {args.out}: {index / FPS:.1f} s")


if __name__ == "__main__":
    main()
