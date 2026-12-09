import unittest
from multiprocessing import get_context
from threading import Event
from time import sleep
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine.livemirror_engine import Keyframe, LiveMirror, NativeParseSession, encode_tracked_layer, resize_mask
from engine.local_keyframe_worker import read_layer, write_layer
from engine.realtime_v30 import LIVEMIRROR_PROTO, PIXELS, REQUEST, RESPONSE, create_service, recent_parse, remember_parse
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


    def test_live_window_replies_to_every_queued_frame(self):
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
                    for offset in range(2, 7):
                        ws.send_bytes(camera_request(seq + offset))
                    release.set()
                    replies = [RESPONSE.unpack_from(ws.receive_bytes()) for _ in range(6)]
                    self.assertEqual([(reply[2], reply[5]) for reply in replies],
                                     [(1, seq + step) for step in range(1, 7)])
                    ws.close()
                    sleep(.05)
                finally:
                    release.set()

    def test_crop_mask_uses_full_frame_pixel_centers(self):
        field = np.linspace(0, 1, 80 * 144, dtype=np.float32).reshape(80, 144)
        full = resize_mask(field, 576, 320)
        crop = resize_mask(field, 576, 320, (71, 69, 435, 253))
        np.testing.assert_allclose(crop, full[69:253, 71:435], atol=.0003)

    def test_bootstrap_cache_has_camera_scope_resolution_and_expiry(self):
        parser = NativeParseSession(lambda _: self.parse, fast_tracking=True)
        snapshot = parser._parse(self.rgb, 10.)
        cache = {}
        key = ("http://127.0.0.1:8768", "a" * 32, 576, 320)
        remember_parse(cache, key, snapshot, 10.1)
        self.assertIs(recent_parse(cache, key, 10.5), snapshot)
        self.assertIsNone(recent_parse(cache, (key[0], "b" * 32, *key[2:]), 10.5))
        self.assertIsNone(recent_parse(cache, (key[0], key[1], 384, 576), 10.5))
        self.assertIs(recent_parse(cache, key, 12.49), snapshot)
        self.assertIsNone(recent_parse(cache, key, 12.5))

    def test_cold_and_warm_connections_queue_the_first_camera_frame(self):
        def camera_packet(sequence):
            payload = camera_request(sequence)
            magic, version, _, width, height, seq, sent = REQUEST.unpack_from(payload)
            return (REQUEST.pack(magic, version, 0, width, height, seq, sent)
                    + payload[REQUEST.size:REQUEST.size + 33 * 4 * 4 + width * height * 3])

        renderer = RendererStub()
        app = create_service(None, keyframe_renderer=renderer, fast_tracking=True)
        with (
            patch("training.real_sources_v31.SemanticParser", return_value=lambda _: self.parse),
            TestClient(app, headers={"Origin": "http://127.0.0.1:8768"}) as client,
        ):
            camera = "a" * 32
            for seq, expected in ((1, "fresh"), (2, "cached")):
                path = f"/ws?camera_session={camera}&trace_id=trace{seq}"
                with client.websocket_connect(path, subprotocols=[LIVEMIRROR_PROTO]) as ws:
                    ws.send_bytes(camera_packet(seq))
                    ws.receive_bytes()
                    ws.close()
                    sleep(.03)
                trace = client.get("/metrics").json()["switch_trace_progress"][-1]
                self.assertEqual(trace["first_parse"], expected)
                self.assertEqual(trace["first_frame_id"], seq)
                self.assertEqual(trace["first_capture_id"], seq)
                self.assertEqual(trace["superseded"], 0)


    def test_compact_layer_preserves_visible_composite(self):
        height, width = 192, 288
        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        alpha = np.clip((1 - ((xx-144)/132)**2 - ((yy-96)/90)**2) * 3, 0, 1)
        colors = np.stack((xx/width, yy/height, .4 + .2*np.sin(xx*.05)), axis=-1)
        shift = np.float32([[1, 0, 1.25], [0, 1, -.5]])
        protected = np.clip((yy - 173) / 18, 0, 1)
        background = np.full((height, width, 3), 73, dtype=np.uint8)
        for alpha16 in (False, True):
            with self.subTest(alpha16=alpha16):
                frame = Keyframe(self.key.gray, colors * alpha[..., None], alpha, 1, 0., 0.)
                reference = frame.affine_layer(shift, (width, height))
                frame.compact_for_tracking(background, alpha16=alpha16)
                self.assertEqual(frame.premultiplied_rgba.dtype, np.uint8)
                self.assertEqual(frame.premultiplied_rgba.nbytes * 4, reference.nbytes)
                if alpha16:
                    self.assertLess(frame.tracking_alpha16.nbytes, width * height * 2)
                else:
                    self.assertIsNone(frame.tracking_alpha16)
                moved = frame.affine_layer(shift, (width, height))
                with patch("engine.livemirror_engine.cv2.remap", wraps=cv2.remap) as remap:
                    np.testing.assert_array_equal(frame.remap_layer(xx - 1.25, yy + .5), moved)
                    self.assertEqual(remap.call_count, 2 if alpha16 else 1)
                outputs = []
                for layer in (reference, moved):
                    rgb, mask = encode_tracked_layer(layer, protected, .8)
                    composite = (rgb.astype(np.float32) * mask[..., None] + 73. * (255 - mask[..., None])) / 255
                    outputs.append(np.rint(composite))
                # This constructed gradient stresses wide translucent areas.
                # The 60 dB release threshold is measured separately on dev-18.
                self.assertGreaterEqual(cv2.PSNR(*[img.astype(np.uint8) for img in outputs]), 48.)
                self.assertLessEqual(np.abs(outputs[0] - outputs[1]).max(), 2. if alpha16 else 3.)

    def test_depth_two_tracking_replies_in_frame_order(self):
        renderer = RendererStub()
        entered, second_ready, release = Event(), Event(), Event()
        render = LiveMirror.render_frame

        def delayed(mirror, job, rgb, *args, **kwargs):
            marker = int(rgb[0, 0, 0])
            if marker == 1:
                entered.set()
                if not release.wait(5.):
                    raise TimeoutError("Test did not release the first render")
            patch = render(mirror, job, rgb, *args, **kwargs)
            if marker == 2:
                second_ready.set()
            return patch

        def packet(seq, marker):
            data = bytearray(camera_request(seq))
            data[PIXELS] = marker
            return bytes(data)

        app = create_service(None, keyframe_renderer=renderer, fast_tracking=True, pipelined_tracking=True)
        with (
            patch.object(LiveMirror, "render_frame", delayed),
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
                    ws.send_bytes(packet(seq + 1, 1))
                    self.assertTrue(entered.wait(5.))
                    ws.send_bytes(packet(seq + 2, 2))
                    self.assertTrue(second_ready.wait(5.))
                    release.set()
                    self.assertEqual([RESPONSE.unpack_from(ws.receive_bytes())[5] for _ in range(2)], [seq + 1, seq + 2])
                    ws.close()
                    sleep(.05)
                finally:
                    release.set()
