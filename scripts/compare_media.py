"""Compare decoded video frames, PCM audio, and stream timings of two outputs."""

import argparse
import json
import subprocess


def signature(path):
    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,pix_fmt,r_frame_rate,nb_frames,sample_rate,channels,start_time,duration",
            "-of",
            "json",
            path,
        ]
    )
    hashes = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "rawvideo",
            "-c:a",
            "pcm_f32le",
            "-threads",
            "1",
            "-f",
            "streamhash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    return {
        "streams": json.loads(info)["streams"],
        "decoded_sha256": hashes.splitlines(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    before, after = signature(args.baseline), signature(args.candidate)
    print(
        json.dumps(
            {"equal": before == after, "baseline": before, "candidate": after}, indent=2
        )
    )
    raise SystemExit(0 if before == after else 1)
