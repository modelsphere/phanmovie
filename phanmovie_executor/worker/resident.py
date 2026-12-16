"""Inference subprocess bound to one resident GPU group."""

from collections import Counter
from contextlib import contextmanager
import gc
import logging
import os
import pickle
import socket
import sys
import traceback

from phanmovie_executor.models.loading import load_counts
from phanmovie_executor.worker.cli_runner import build_cli_argv, settings_for_job
from phanmovie_executor.worker.pool_protocol import send_reply

logger = logging.getLogger(__name__)


@contextmanager
def _job_log(path):
    with open(path, "ab", buffering=0) as log:
        stdout, stderr = os.dup(1), os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                yield
            except BaseException:
                traceback.print_exc()
                raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout, 1)
            os.dup2(stderr, 2)
            os.close(stdout)
            os.close(stderr)


def main(fd: int) -> None:
    logging.basicConfig(
        level=os.environ.get("PHANMOVIE_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    counts = Counter()
    load_counts.set(counts)
    pipeline = None
    recipe = None
    with socket.socket(fileno=fd) as conn, conn.makefile("rb") as requests:
        while True:
            try:
                request = pickle.load(requests)
            except EOFError:
                return
            msg = request["msg"]
            with _job_log(request["log_path"]):
                from phanmovie_executor.pipelines.resident_two_stages import ResidentTwoStages, parse_args

                settings = settings_for_job(msg, request["settings"])
                argv = build_cli_argv(msg, settings_snapshot=settings)
                args = parse_args(argv[3:], settings["transformer_path"])
                key = (
                    settings["transformer_path"], settings["text_encoder_path"],
                    settings["video_vae_path"], settings["audio_vae_path"],
                    settings["duration_head_path"], settings["spatial_upsampler_path"],
                    settings["style_lora_path"], settings["style_lora_strength"],
                    settings["distilled_lora_path"], settings["distilled_lora_strength"],
                    args.diffvae_optimization,
                )
                if pipeline is None or recipe != key:
                    if pipeline is not None:
                        pipeline = None
                        _release_memory()
                    pipeline = ResidentTwoStages(args)
                    recipe = key
                    logger.info("resident recipe loaded pid=%s", os.getpid())
                else:
                    logger.info("resident recipe hit pid=%s", os.getpid())
                pipeline.run(args, msg.work_dir)
                _trim_decode_cache(pipeline.decode_device)
            send_reply(conn, {"loads": counts})


def _trim_decode_cache(device):
    import torch

    with torch.cuda.device(device):
        torch.cuda.empty_cache()


def _release_memory():
    import torch

    gc.collect()
    for gpu in range(torch.cuda.device_count()):
        with torch.cuda.device(gpu):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(int(sys.argv[1]))
