"""Own the local FASHN model in one child of the realtime service."""

from concurrent.futures import CancelledError
from multiprocessing import get_context
import os
from threading import Thread
from time import perf_counter

from .livemirror_engine import KeyframeRenderer, keyframe_thread_qos


def _worker(control, parent_alive, cancelled, settings):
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
                result = renderer.make(*arguments[:5], garment=arguments[5], cancelled=lambda: bool(cancelled.value))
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

    def start(self):
        if self.worker is None:
            self.worker_failed = False
            context = get_context("spawn")
            self.control, child = context.Pipe()
            reader, self.parent_alive = context.Pipe(duplex=False)
            self.cancelled = context.RawValue("b", 0)
            self.worker = context.Process(target=_worker, name="fashn-keyframe-worker",
                args=(child, reader, self.cancelled, self.worker_settings), daemon=True)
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
            self.executor = self.worker = None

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
        result = self._call("make", (rgb, parse, points, seed, sequence, garment), category=category, cancelled=cancelled)
        if cancelled is not None and cancelled():
            raise CancelledError("The originating keyframe request ended")
        result.elapsed_ms = (perf_counter() - start) * 1000
        result.ready_at = perf_counter()
        return result
