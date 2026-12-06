"""
Local agent server for the Photoshop plugin.

Loads Grounding DINO and SAM once and keeps them in memory, so each
request takes seconds instead of reloading the models every time.
Listens on 127.0.0.1 only: nothing outside this computer can reach it.
Uses only Python's standard library for HTTP (no extra installs).

Usage (from src/):
    python server.py              # port 8765
    python server.py --port 9000
    python server.py --no-warmup  # load models on the first request
    python server.py --full-sam   # original SAM (slower, larger)
    python server.py --detect-size 800  # detection at full resolution

Endpoints:
    GET  /health  -> {"status": "ok", "models_loaded": true|false}
    POST /infer   body: {"image_path": "...", "instruction": "...",
                         "use_masks": true, "include_mask_data": false}
                  -> the edit command (see edit_command.py). With
                     include_mask_data, target.mask_data holds the mask
                     as base64 bytes (one byte per pixel, 0 or 255),
                     ready for Photoshop's imaging API.
"""

import argparse
import base64
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np


DEFAULT_PORT = 8765


class AgentService:
    """Holds the models and serializes inference requests."""

    def __init__(self, detector=None, segmenter=None,
                 full_sam=False, detect_size=512):
        if detector is None:
            from detection import GroundingDinoDetector

            size = (
                None if detect_size == 800 else
                {"shortest_edge": detect_size,
                 "longest_edge": round(detect_size * 1333 / 800)}
            )
            detector = GroundingDinoDetector(size=size)

        if segmenter is None:
            from segmentation import SamSegmenter, MODEL_ID, FULL_MODEL_ID
            segmenter = SamSegmenter(
                FULL_MODEL_ID if full_sam else MODEL_ID
            )

        self.detector = detector
        self.segmenter = segmenter
        self.models_loaded = False

        # CPU inference is not parallel-friendly; one request at a time
        self._lock = threading.Lock()

    def warm_up(self):
        from instruction_parser import get_nlp

        get_nlp()  # spaCy language model (several seconds on first load)

        for model in (self.detector, self.segmenter):
            if hasattr(model, "_load"):
                model._load()

        self.models_loaded = True

    def infer(self, image_path, instruction, use_masks=True,
              include_mask_data=False):
        from providers import ImageProvider
        from inference import infer_with_provider
        from edit_command import build_edit_command

        path = Path(image_path)

        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with self._lock:
            start = time.perf_counter()

            stage = time.perf_counter()

            provider = ImageProvider(
                path,
                detector=self.detector,
                segmenter=self.segmenter if use_masks else None,
                use_masks=use_masks
            )

            load_time = time.perf_counter() - stage

            stage = time.perf_counter()
            result = infer_with_provider(provider, instruction)
            infer_time = time.perf_counter() - stage

            stage = time.perf_counter()
            command = build_edit_command(result, provider)
            command_time = time.perf_counter() - stage

            self.models_loaded = True

            target = command.get("target")
            mask = (
                provider.masks.get(target["object_id"])
                if target else None
            )

            if include_mask_data and mask is not None:
                target["mask_data"] = encode_mask(mask)

            command["timing_s"] = round(time.perf_counter() - start, 2)

            evidence_time = sum(provider.timings.values())
            command["timing_breakdown"] = {
                "load_image": round(load_time, 3),
                **provider.timings,
                "bayesian_inference": round(
                    max(0.0, infer_time - evidence_time), 3
                ),
                "edit_command": round(command_time, 3)
            }

            print(f"[server] timing: {command['timing_breakdown']}")

        return command


def encode_mask(mask):
    pixels = np.asarray(mask, dtype=np.uint8) * 255

    return {
        "encoding": "base64",
        "format": "gray8",
        "width": int(pixels.shape[1]),
        "height": int(pixels.shape[0]),
        "data": base64.b64encode(pixels.tobytes()).decode("ascii")
    }


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods",
                             "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers",
                             "Content-Type")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {
                    "status": "ok",
                    "models_loaded": service.models_loaded
                })
            else:
                self._send(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/infer":
                self._send(404, {"error": "Not found"})
                return

            try:
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._send(400, {"error": "Request body must be JSON"})
                return

            image_path = request.get("image_path")
            instruction = request.get("instruction")

            if not image_path or not instruction:
                self._send(400, {
                    "error": "image_path and instruction are required"
                })
                return

            try:
                command = service.infer(
                    image_path,
                    instruction,
                    use_masks=request.get("use_masks", True),
                    include_mask_data=request.get(
                        "include_mask_data", False
                    )
                )
                self._send(200, command)

            except FileNotFoundError as error:
                self._send(400, {"error": str(error)})

            except Exception as error:
                traceback.print_exc()
                self._send(500, {"error": f"{type(error).__name__}: {error}"})

        def log_message(self, format, *args):
            print(f"[server] {self.address_string()} {format % args}")

    return Handler


def create_server(service, port=DEFAULT_PORT):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(service))


def main():
    parser = argparse.ArgumentParser(description="Editing agent server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-warmup", action="store_true",
                        help="load models on the first request instead")
    parser.add_argument("--full-sam", action="store_true",
                        help="use the original SAM instead of SlimSAM")
    parser.add_argument("--detect-size", type=int, default=512,
                        help="shortest image side for detection "
                             "(800 = model default)")
    args = parser.parse_args()

    service = AgentService(
        full_sam=args.full_sam,
        detect_size=args.detect_size
    )

    if not args.no_warmup:
        print("Loading models (first run downloads them)...")
        start = time.perf_counter()
        service.warm_up()
        print(f"Models loaded in {time.perf_counter() - start:.1f} s")

    server = create_server(service, args.port)
    print(f"Agent server running at http://127.0.0.1:{args.port}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        server.server_close()


if __name__ == "__main__":
    main()