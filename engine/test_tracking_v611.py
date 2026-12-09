import unittest
from multiprocessing import get_context
from threading import Event
from time import sleep
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from engine.livemirror_engine import Keyframe, LiveMirror, NativeParseSession
from engine.local_keyframe_worker import read_layer, write_layer
from engine.realtime_v30 import LIVEMIRROR_PROTO, RESPONSE, create_service
from engine.test_garments_v60 import RendererStub, camera_request


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((320, 576, 3), dtype=np.uint8)
        self.pose = np.zeros((33, 4), dtype=np.float32)
        self.pose[11], self.pose[12] = (.65, .4, 0, 1), (.35, .4, 0, 1)
        self.parse = np.zeros((6, 80, 144), dtype=np.float32)
        self.parse[0] = 1
        self.parse[0, 4:72, 35:110] = 0
        self.parse[3, 4:33, 63:88] = 1
        self.parse[4, 33:72, 35:110] = 1
        a = np.zeros(self.rgb.shape[:2], np.float32)
        a[86:270, 190:385] = .95
        layer = np.repeat(a[..., None] * .5, 3, axis=-1)
        self.key = Keyframe(np.zeros((180, 320), np.uint8), layer, a, 1, 50., 0.,
                            points_k=self.pose, face_alpha=0.)

    def test_response_shares_only_support_and_retains_exact_float_values(self):
        shared = get_context("spawn").RawArray("f", self.key.premultiplied_rgba.size)
        metadata = write_layer(self.key, shared)
        new = read_layer(metadata, shared)
        self.assertEqual(self.key.support, new.support)
        self.assertEqual(self.key.face_alpha, new.face_alpha)
        np.frombuffer(shared, dtype=np.float32).fill(7.)
        np.testing.assert_array_equal(new.premultiplied_rgba, self.key.premultiplied_rgba)

    def test_single_residual_path_during_fade(self):
        mirror = LiveMirror(None, 0, fast_tracking=True)
        mirror.previous = self.key
        mirror.current = self.key
        mirror.fade_frames = 1
        with patch.object(mirror, "warp", wraps=mirror.warp) as warp:
            mirror.render(self.rgb, self.parse, self.pose)
        self.assertEqual(warp.call_count, 2)
        self.assertFalse(warp.call_args.kwargs["residual"])

    def test_reuse_precomputed_parse_masks_for_new_frames(self):
        parser = NativeParseSession(lambda _: self.parse, fast_tracking=True)
        snapshot = parser._parse(self.rgb, 0.)
        mirror = LiveMirror(None, 0, fast_tracking=True)
        mirror.current = self.key
        with patch("engine.livemirror_engine.outside_person", side_effect=AssertionError("hot path")):
            frame, _ = mirror.render(self.rgb, self.parse, self.pose, native=(parser, snapshot))
            _, copy = parser.tracking_masks(snapshot, self.rgb)
        self.assertIs(copy.base, snapshot.maps)
        alpha = np.frombuffer(frame, np.uint8).reshape(320, 576, 4)[..., 3]
        self.assertEqual(alpha[105, 295], 0)
        self.assertGreater(alpha[175, 295], 230)

    def test_roi_flow_preserves_original_pixel_centers(self):
        legacy, fast = LiveMirror(None, 0), LiveMirror(None, 0, fast_tracking=True)
        flow = np.full((180, 320, 2), (.75, .5), dtype=np.float32)
        with patch.object(legacy, "residual_flow", return_value=flow), patch.object(fast, "residual_flow", return_value=flow):
            old, old_bounds = legacy.warp(self.key, self.key.gray, 576, 320, self.pose)
            new, new_bounds = fast.warp(self.key, self.key.gray, 576, 320, self.pose)
        self.assertEqual(old_bounds, new_bounds)
        np.testing.assert_array_equal(old, new)


    def test_superseded_frame_gets_ack_and_latest_frame_is_processed(self):
        renderer = RendererStub()
        block, entered, release = Event(), Event(), Event()
        render = LiveMirror.render

        def blocked_render(*args, **kwargs):
            if block.is_set():
                entered.set()
                if not release.wait(5.):
                    raise TimeoutError("Test did not release the in-flight render")
            return render(*args, **kwargs)

        app = create_service(None, keyframe_renderer=renderer, fast_tracking=True)
        with (
            patch.object(LiveMirror, "render", blocked_render),
            TestClient(app, headers={"Origin": "http://127.0.0.1:8768"}) as client,
        ):
            with client.websocket_connect("/ws", subprotocols=[LIVEMIRROR_PROTO]) as ws:
                for seq in range(1, 20):
                    ws.send_bytes(camera_request(seq))
                    if RESPONSE.unpack_from(ws.receive_bytes())[2] == 1:
                        break
                    sleep(.01)
                else:
                    self.fail("The initial keyframe did not arrive")
                try:
                    block.set()
                    ws.send_bytes(camera_request(seq + 1))
                    self.assertTrue(entered.wait(5.))
                    ws.send_bytes(camera_request(seq + 2))
                    ws.send_bytes(camera_request(seq + 3))
                    ws.send_bytes(camera_request(seq + 4))
                    _, _, method, _, _, frame_id, *_ = RESPONSE.unpack_from(ws.receive_bytes())
                    self.assertEqual((method, frame_id), (4, seq + 2))
                    release.set()
                    replies = [RESPONSE.unpack_from(ws.receive_bytes())[5] for _ in range(3)]
                    self.assertEqual(replies, [seq + 1, seq + 3, seq + 4])
                    ws.close()
                    sleep(.05)
                finally:
                    release.set()
