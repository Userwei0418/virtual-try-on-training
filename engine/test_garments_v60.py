"""Verify garment cache reuse and WS isolation when a browser changes garments."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from engine.garment_library import GarmentLibrary, load_garment
from engine.livemirror_engine import Keyframe, body_context, small_gray
from engine.realtime_v30 import LIVEMIRROR_PROTO, MAGIC, PATCH_BOUNDS, REQUEST, RESPONSE, create_service
from training.fashn_v15 import FashnV15
from training.garments_v60 import normalize


class TinyCore(torch.nn.Module):
    patch_size = 12

    def __init__(self):
        super().__init__()
        self.garment_embedder = torch.nn.AvgPool2d(12)

    @staticmethod
    def pe_embedder(ids):
        return ids[:, None, :, :, None]


def prepare(value):
    tokens = value.flatten(2).transpose(1, 2)
    return tokens, torch.zeros((1, tokens.shape[1], 3))


def photo(color):
    image = Image.new("RGBA", (128, 128))
    image.paste(color, (24, 20, 104, 108))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def camera_request(sequence):
    points = np.zeros((33, 4), "<f4")
    points[11:13] = [(.36, .4, 0, .9), (.64, .4, 0, .9)]
    points[13:15] = [(.30, .65, 0, .9), (.70, .65, 0, .9)]
    parse = np.zeros((6, 54, 96), dtype=np.uint8)
    parse[4] = 255
    return (REQUEST.pack(MAGIC, 4, 1, 576, 320, sequence, float(sequence))
            + points.tobytes() + bytes(576 * 320 * 3) + parse.tobytes())


class RendererStub:
    agnostic_mode = None
    semantic_parser = object()
    remote_url = None

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)

    def start(self):
        pass

    def close(self):
        self.executor.shutdown()

    def ready(self):
        return True

    def make(self, rgb, parse, points, seed, sequence, *, garment=None, cancelled=None):
        if garment:
            with Image.open(garment[1]) as image:
                shirt = np.array(image.getpixel((image.width // 2, image.height // 2))[:3], np.float32) / 255
        else:
            shirt = np.zeros(3, np.float32)
        alpha = np.zeros(rgb.shape[:2], np.float32)
        alpha[112:290, 180:396] = 1.
        return Keyframe(small_gray(rgb), shirt * alpha[..., None], alpha, sequence, 2., 0., points_k=points)


class GarmentV60Tests(unittest.TestCase):
    def test_arbitrary_garment_needs_visible_elbow_and_torso(self):
        points = np.zeros((33, 4), np.float32)
        points[11:13] = [(.36, .4, 0, .9), (.64, .4, 0, .9)]
        self.assertFalse(body_context(points, 576, 320)["half_body_supported"])
        points[13] = (.30, .65, 0, .9)
        self.assertTrue(body_context(points, 576, 320)["half_body_supported"])
        points[[11, 12], 1] = .65
        self.assertFalse(body_context(points, 576, 320)["half_body_supported"])

    def test_uniform_background_uses_studio_alpha_but_clutter_uses_neural_matting(self):
        mask = np.zeros((128, 128), np.uint8)
        mask[24:104, 30:100] = 255
        rgb = np.full((128, 128, 3), 240, np.uint8)
        rgb[mask != 0] = (15, 80, 32)
        neural = Mock(return_value=mask)
        clean = np.asarray(normalize(Image.fromarray(rgb), neural, prefer_studio=True))
        neural.assert_not_called()
        self.assertTrue(np.all(clean[clean[..., 3] != 0][:, :3] == (15, 80, 32)))
        rgb[:, :2] = 60
        normalize(Image.fromarray(rgb), neural, prefer_studio=True)
        neural.assert_called_once()

    def test_repeat_upload_can_reuse_cached_alpha(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.jsonl").write_text("")
            library = GarmentLibrary(root, root / "uploads")
            sample = photo((70, 30, 20, 255))
            with patch("engine.garment_library.load_garment", wraps=load_garment) as matting:
                self.assertEqual(library.upload(sample), library.upload(sample))
                self.assertEqual(matting.call_count, 1)

    def test_catalog_skips_heldout_images_before_opening_assets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            reserved = "a" * 64
            (root / "manifest.jsonl").write_text(json.dumps({"garment_id": reserved, "split": "heldout",
                                                           "path": f"heldout/{reserved}.png"}) + "\n")
            library = GarmentLibrary(root, root / "uploads")
            self.assertEqual(library.list(), [])
            with self.assertRaises(KeyError):
                library.path(reserved)

    def test_close_stops_diffusion_before_the_next_step(self):
        runtime = FashnV15.__new__(FashnV15)
        runtime.device = torch.device("cpu")
        runtime.dtype = torch.float32
        runtime.utils = SimpleNamespace(get_rf_schedule=lambda **_: (0., .35, .7, 1.))
        closed = Event()
        called = []

        def velocity(value, *_args, **_kwargs):
            called.append(True)
            closed.set()
            return value

        runtime.velocity = velocity
        sample = torch.ones(1, 3, 2, 2)
        with self.assertRaises(CancelledError):
            runtime.euler(sample, sample, sample, 3, cancelled=closed.is_set)
        self.assertEqual(len(called), 1)

    def test_disconnected_websocket_releases_renderer_slot(self):
        renderer = RendererStub()
        started, stopped = Event(), Event()

        def render(*_args, cancelled, **_kwargs):
            started.set()
            for _ in range(200):
                if cancelled():
                    stopped.set()
                    raise CancelledError
                sleep(.01)
            raise TimeoutError("WebSocket never cancelled its keyframe")

        renderer.make = render
        app = create_service(None, keyframe_renderer=renderer)
        with TestClient(app, headers={"Origin": "http://127.0.0.1:8768"}) as client:
            with client.websocket_connect("/ws", subprotocols=[LIVEMIRROR_PROTO]) as ws:
                ws.send_bytes(camera_request(1))
                self.assertEqual(RESPONSE.unpack_from(ws.receive_bytes())[2], 3)
                self.assertTrue(started.wait(1.))
                ws.close()
                self.assertTrue(stopped.wait(1.))
            self.assertEqual(renderer.executor.submit(lambda: "free").result(timeout=1.), "free")

    def test_conditioning_changes_and_reuses_original_tokens(self):
        a = Image.new("RGB", (24, 24), (255, 0, 0))
        b = Image.new("RGB", (24, 24), (0, 255, 0))
        with patch("training.fashn_v15.upstream", return_value=(
                SimpleNamespace(prepare=prepare), SimpleNamespace(draw_pose=None), None)):
            net = FashnV15(Path("."), a, "cpu", (24, 24), core=TinyCore(), dtype=torch.float32,
                           load_pose_detector=False, pad_mode="zero")
        first = net.garment_tokens
        null_tokens = net.null_garment_tokens
        self.assertFalse(net.set_garment(b))
        self.assertFalse(torch.equal(first, net.garment_tokens))
        self.assertIs(null_tokens, net.null_garment_tokens)
        self.assertTrue(net.set_garment(a))
        self.assertIs(first, net.garment_tokens)

    def test_garment_switch_starts_new_stream_without_stale_keyframes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            library = GarmentLibrary(root, root / "uploads")
            app = create_service(None, keyframe_renderer=RendererStub(), garment_library=library)
            with TestClient(app, headers={"Origin": "http://127.0.0.1:8768"}) as client:
                ids = [client.post("/garments", content=photo(color), headers={"Content-Type": "image/png"}).json()["garment_id"]
                       for color in ((255, 0, 0, 255), (0, 255, 0, 255))]
                self.assertEqual(len(client.get("/garments").json()), 2)
                for selected, expected in zip(ids, (0, 1), strict=True):
                    selection = client.post("/garment/select", json={"garment_id": selected})
                    self.assertEqual(selection.status_code, 200)
                    with client.websocket_connect("/ws?garment_id=" + selected, subprotocols=[LIVEMIRROR_PROTO]) as ws:
                        got = []
                        for index in range(1, 7):
                            ws.send_bytes(camera_request(index))
                            frame = ws.receive_bytes()
                            method = RESPONSE.unpack_from(frame)[2]
                            if index == 1:
                                self.assertEqual(method, 3, "new stream exposed an old keyframe")
                            if method == 1:
                                pixel = np.frombuffer(frame, np.uint8, offset=RESPONSE.size+PATCH_BOUNDS.size).reshape(-1, 4)
                                painted = pixel[pixel[:, 3] > 0, :3]
                                got.append(int(painted.mean(0).argmax()))
                            sleep(.025)
                        self.assertTrue(got)
                        self.assertEqual(got, [expected] * len(got))
                        ws.close()
                        sleep(.05)


if __name__ == "__main__":
    unittest.main()
