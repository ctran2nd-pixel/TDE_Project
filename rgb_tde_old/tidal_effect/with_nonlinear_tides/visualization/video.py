"""Command-line rendering and FFmpeg encoding.

The renderer reads results/ and data/ below --root.
"""

import argparse
from pathlib import Path
import subprocess
import time

from .movie import Movie
from .style import WIDTH, HEIGHT, FPS


def main():
    """Parse rendering options and write either preview frames or an MP4."""
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--case", choices=["binary", "capture"], required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "videos")
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Short encoding check, not a production time window",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    movie = Movie(args.root, args.case)
    stem = "binary-density" if args.case == "binary" else "tidal-capture-density"
    if args.preview:
        for j, fraction in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
            movie.frame(round(fraction * (movie.nt - 1))).save(
                args.out / f"{stem}-preview-{j}.png"
            )
        movie.write_metadata(args.out / f"{stem}-preview-metadata.json")
        print("Previews complete", flush=True)
        return
    destination = args.out / f"{stem}.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-threads",
        "2",
        str(destination),
    ]
    count = args.frames or movie.nt
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i in range(count):
            frame = movie.frame(i)
            process.stdin.write(frame.tobytes())
            if i % 60 == 0:
                print(
                    f"{args.case}: frame {i}/{count}, {time.time() - movie.start_wall:.1f}s",
                    flush=True,
                )
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
    except BaseException:
        process.kill()
        process.wait()
        raise
    movie.write_metadata(args.out / f"{stem}-metadata.json")
    print(f"Saved {destination}", flush=True)
