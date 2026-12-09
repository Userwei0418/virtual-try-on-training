"""Own the local FASHN model in one child of the realtime service."""

from concurrent.futures import CancelledError
from multiprocessing import get_context
import os
from threading import Thread
from time import perf_counter

import numpy as np

from .livemirror_engine import Keyframe, KeyframeRenderer, keyframe_thread_qos


# The supported v30 transport frames are 576x320 and 384x576.
MAX_LAYER_VALUES = 576 * 384 * 4
MAX_RGB_VALUES = 576 * 384 * 3
MAX_PARSE_VALUES = 256 * 384 * 6


def shared_view(shared, shape, dtype):
    return np.frombuffer(shared, dtype=dtype, count=int(np.prod(shape))).reshape(shape)


def write_layer(frame, shared):
    left, top, right, bottom = frame.support
    layer = frame.premultiplied_rgba[top:bottom, left:right]
    if layer.size > len(shared):
        raise ValueError("Keyframe exceeds its shared layer buffer")
    np.copyto(shared_view(shared, layer.shape, np.float32), layer)
    return (frame.alpha.shape, frame.support, frame.gray, frame.sequence, frame.elapsed_ms,
            frame.ready_at, frame.generated, frame.pose_aligned, frame.points_k,
            frame.sample_ms, frame.face_alpha)


def read_layer(result, shared):
    shape, bounds, gray, sequence, elapsed, ready, generated, aligned, points, sample, face_alpha = result
    left, top, right, bottom = bounds
    crop_shape = (bottom - top, right - left, 4)
    layer = shared_view(shared, crop_shape, np.float32)
    # Future requests may overwrite shared storage. Keep an independent layer
    # for tracking and for the five-frame transition.
    rgba = np.zeros((*shape, 4), dtype=np.float32)
    np.copyto(rgba[top:bottom, left:right], layer)
    return Keyframe(gray, rgba[..., :3], rgba[..., 3], sequence, elapsed, ready, generated=generated,
                    pose_aligned=aligned, points_k=points, sample_ms=sample, face_alpha=face_alpha,
                    storage=rgba, bounds=bounds)



def _worker(control, parent_alive, cancelled, shared, settings):
    def watch_parent():
        # This connection has one writer, owned by the service process. Its
        # EOF also covers a service killed while an MLX command is running.
        try:
            parent_alive.recv_bytes()
        except (EOFError, OSError):
            pass
        os._exit(0)

    Thread(target=watch_parent, daemon=True).start()
    keyframe_thread_qos()
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    renderer = KeyframeRenderer(**settings)
    if renderer.hybrid_official:
        from training.real_sources_v31 import SemanticParser
        renderer.semantic_parser = SemanticParser()
    while True:
        try:
            operation, arguments, category = control.recv()
        except EOFError:
            return
        try:
            if operation == "warm":
                renderer.prewarm_garments = arguments
                renderer.warm_local()
                result = None
            elif operation == "make":
                renderer.garment_category = lambda _identifier: category
                rgb_shape, parse_shape, points, seed, sequence, garment = arguments
                rgb = shared_view(shared[0], rgb_shape, np.uint8)
                parse = shared_view(shared[1], parse_shape, np.float32)
                keyframe = renderer.make(rgb, parse, points, seed, sequence,
                                         garment=garment, cancelled=lambda: bool(cancelled.value))
                result = write_layer(keyframe, shared[2])
            else:
                raise ValueError("Unknown local keyframe operation")
            memory = renderer.net.memory_report() if renderer.net is not None else None
            control.send(("ok", result, renderer.loaded_lora_sha256, tuple(renderer.garment_conditioning), memory))
        except CancelledError:
            control.send(("cancelled",))
        except Exception as error:
            control.send(("error", type(error).__name__, str(error)))


class ProcessKeyframeRenderer(KeyframeRenderer):
    def __init__(self, **settings):
        super().__init__(**settings)
        if self.device != "mlx" or self.remote_url:
            raise ValueError("The local keyframe process requires MLX without a remote worker")
        self.worker_settings = settings
        self.worker = self.control = self.parent_alive = self.cancelled = None
        self.worker_failed = False
        self.keyframe_memory = None
        self.shared = None
        self.keyframe_transport = None

    def start(self):
        if self.worker is None:
            self.worker_failed = False
            context = get_context("spawn")
            self.control, child = context.Pipe()
            reader, self.parent_alive = context.Pipe(duplex=False)
            self.cancelled = context.RawValue("b", 0)
            self.shared = (context.RawArray("B", MAX_RGB_VALUES),
                           context.RawArray("f", MAX_PARSE_VALUES),
                           context.RawArray("f", MAX_LAYER_VALUES))
            self.worker = context.Process(target=_worker, name="fashn-keyframe-worker",
                args=(child, reader, self.cancelled, self.shared, self.worker_settings), daemon=True)
            try:
                self.worker.start()
            except BaseException:
                self.control.close()
                self.parent_alive.close()
                self.worker = None
                raise
            finally:
                child.close()
                reader.close()
        super().start()

    def close(self):
        if self.worker is not None:
            self.parent_alive.close()
            self.worker.join(timeout=2)
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join(timeout=2)
            if self.worker.is_alive():
                self.worker.kill()
                self.worker.join()
            # Reap the executor after EOF has released its request thread.
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.control.close()
            self.worker.close()
            self.executor = self.worker = self.shared = None

    def ready(self):
        return not self.worker_failed and super().ready()

    def prepare(self):
        raise RuntimeError("FASHN must be loaded by the local keyframe child")

    def _call(self, operation, arguments=(), *, category="tshirt", cancelled=None):
        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        self.cancelled.value = 0
        try:
            self.control.send((operation, arguments, category))
            while not self.control.poll(.02):
                if cancelled is not None and cancelled():
                    self.cancelled.value = 1
            response = self.control.recv()
        except (EOFError, OSError) as error:
            self.worker_failed = True
            raise RuntimeError("The local FASHN worker disconnected") from error
        if response[0] == "cancelled":
            raise CancelledError("The originating keyframe request ended")
        if response[0] == "error":
            raise RuntimeError(f"Local worker {response[1]}: {response[2]}")
        _, result, self.loaded_lora_sha256, cached, self.keyframe_memory = response
        self.garment_conditioning.clear()
        self.garment_conditioning.extend(cached)
        self.last_backend = self.device
        return result

    def warm_local(self):
        self._call("warm", self.prewarm_garments)

    def make(self, rgb, parse, points, seed, sequence, *, garment=None, cancelled=None):
        category = self.garment_category(garment[0]) if garment is not None and self.garment_category else "tshirt"
        start = perf_counter()
        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        # The same executor owns the entire exchange. Neither process may
        # overwrite an input while the worker is generating its output.
        np.copyto(shared_view(self.shared[0], rgb.shape, np.uint8), rgb)
        np.copyto(shared_view(self.shared[1], parse.shape, np.float32), parse)
        result = self._call("make", (rgb.shape, parse.shape, points, seed, sequence, garment),
                            category=category, cancelled=cancelled)
        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        frame = read_layer(result, self.shared[2])
        frame.ready_at = perf_counter()
        total_ms = (frame.ready_at - start) * 1000
        left, top, right, bottom = frame.support
        self.keyframe_transport = {"shared_input_bytes": rgb.nbytes + parse.nbytes,
                                   "shared_layer_bytes": (bottom-top) * (right-left) * 16,
                                   "inline_array_bytes": frame.gray.nbytes + (0 if frame.points_k is None else frame.points_k.nbytes),
                                   "bridge_overhead_ms": max(0., total_ms - frame.elapsed_ms)}
        frame.elapsed_ms = total_ms
        return frame
