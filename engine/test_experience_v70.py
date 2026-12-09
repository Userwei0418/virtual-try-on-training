import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from engine.articulated_v70 import SleeveGrid
from engine.livemirror_engine import Keyframe, LiveMirror, body_context, encode_tracked_layer, small_gray
from engine.realtime_v30 import HD_ROI, LIVEMIRROR_HD_PROTO, MAGIC, REQUEST, decode_request, tracking_size
from training.experience_v70 import garment_finish, localized_erasure, neckline_alpha_support, retained_sleeve, sleeve_type
from training.hybrid_teacher_v60 import HybridConditioner


def hd_packet(rgb, box, *, raw_context=False):
    h,w=rgb.shape[:2]
    x,y,r,b=box
    context=(160,90) if w>=h else (90,160)
    crop=rgb[y:b,x:r]
    def encode(image):
        return cv2.imencode(".jpg",cv2.cvtColor(image,cv2.COLOR_RGB2BGR))[1].tobytes()
    background=b""
    if box!=(0,0,w,h):
        thumbnail=cv2.resize(rgb,context)
        background=thumbnail.tobytes() if raw_context else encode(thumbnail)
    image=encode(crop)
    return (REQUEST.pack(MAGIC,4,6 if raw_context else 2,w,h,1,1.) + bytes(33*16) +
            HD_ROI.pack(x,y,r-x,b-y,len(image),len(background)) + image + background)


def motion_fixture():
    w,h=1280,720
    points=np.zeros((33,4),dtype=np.float32)
    xy={11:(745,253),12:(531,253),13:(847,360),14:(463,366),15:(900,505),16:(415,504),
        23:(705,600),24:(575,600)}
    alpha=np.zeros((h,w),dtype=np.float32)
    cv2.fillConvexPoly(alpha,np.int32([[525,247],[752,247],[757,614],[524,614]]),1)
    for a,b in ((11,13),(12,14),(13,15),(14,16)):
        cv2.line(alpha,xy[a],xy[b],1,58)
    for i,(x,y) in xy.items():
        points[i]=(x/w,y/h,0,1)
    color=np.zeros((h,w,3),dtype=np.uint8)
    color[alpha>0]=(40,128,177)
    cv2.line(color,(801,287),(798,319),(215,120,48),5)
    marker=np.array((891,480),dtype=np.float32)
    cv2.circle(color,tuple(marker.astype(int)),11,(235,23,39),-1)
    rgb=np.full_like(color,210)
    key=Keyframe(small_gray(rgb),color.astype(np.float32)/255*alpha[...,None],alpha,1,0.,0.,points_k=points)
    return rgb,key,marker


def raised_pose(original,t):
    h,w=720,1280
    points=original.copy()
    shoulder=original[11,:2]*[w,h]
    original_elbow=original[13,:2]*[w,h]
    elbow=shoulder+(original_elbow-shoulder) @ rotate(-.96*t).T
    wrist=elbow+((original[15,:2]-original[13,:2])*[w,h]) @ rotate(-1.75*t).T
    points[[13,15],:2]=np.array([elbow,wrist])/[w,h]
    return points


def rotate(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.float32(((c,-s),(s,c)))


class ExperienceTests(unittest.TestCase):
    def test_hd_packet_preserves_offset_portrait_and_rejects_dimensions(self):
        for w,h in ((1280,720),(720,1280)):
            rgb=np.zeros((h,w,3),dtype=np.uint8)
            rgb[44:324,96:422]=(231,42,67)
            for raw_context in (False,True):
                packet=hd_packet(rgb,(96,44,422,324),raw_context=raw_context)
                *_,pixels,pose,parse=decode_request(packet,LIVEMIRROR_HD_PROTO)
                self.assertEqual(pixels.shape,rgb.shape)
                np.testing.assert_allclose(pixels[80,135],(231,42,67),atol=2)
                np.testing.assert_allclose(pixels[10,14],(0,0,0),atol=2)
                self.assertIsNone(pose)
                corrupt=bytearray(packet)
                corrupt[552:554]=b"\xff\xff"
                with self.assertRaises(ValueError):
                    decode_request(corrupt,LIVEMIRROR_HD_PROTO)

    def test_raw_track_keeps_native_geometry_and_never_decodes_jpeg(self):
        for w,h in ((1280,720),(720,1280)):
            sw,sh=tracking_size(w,h)
            rgb=np.full((sh,sw,3),153,np.uint8)
            packet=REQUEST.pack(MAGIC,4,4,w,h,7,1.)+bytes(33*16)+rgb.tobytes()
            width,height,sequence,_,pixels,_,_=decode_request(packet,LIVEMIRROR_HD_PROTO)
            self.assertEqual((width,height,sequence),(w,h,7))
            self.assertFalse(pixels.flags.owndata)
            np.testing.assert_array_equal(pixels,rgb)
            with self.assertRaises(ValueError):
                decode_request(packet[:-1],LIVEMIRROR_HD_PROTO)

    def test_only_desk_pose_extends_before_centering(self):
        converter = Mock(side_effect=lambda image, **_: image)
        transforms = Mock(AspectPreserveResize=Mock(return_value=converter))
        detector = Mock()
        detector.from_landmarks.return_value = {}
        conditioner = HybridConditioner.__new__(HybridConditioner)
        conditioner.source = ""
        conditioner.detector = detector
        conditioner.transforms = transforms
        conditioner.pose = Mock()
        conditioner.pose.draw_pose.side_effect = lambda _, h, w, **kw: np.zeros((h, w), np.uint8)
        points = np.zeros((33, 4), np.float32)
        points[11:13] = ((.65, .40, 0, .8), (.35, .40, 0, .8))
        rgb = np.full((360, 600, 3), 144, np.uint8)
        rgb[-1] = (95, 115, 132)
        maps = np.zeros((6, 36, 60), np.float32)
        maps[4] = 1.

        def empty_masks(image, *_args, **_kwargs):
            mask = np.zeros(image.shape[:2], dtype=bool)
            return image, mask, mask.copy(), mask.copy()

        with (
            patch("training.hybrid_teacher_v60.apache2_clothing_agnostic_v53", side_effect=empty_masks),
            patch("training.agnostic_v53.visible_roi_v53", return_value=(195, 0, 405, 360)),
        ):
            desk = conditioner.prepare(rgb, points, "tshirt", parse=maps, target_sleeve="short_sleeve")
            detector_image, detector_pose = detector.from_landmarks.call_args.args
            self.assertEqual(desk["roi"], (80, 0, 520, 360))
            np.testing.assert_allclose(detector_pose[11:13, 1], .4 * 360 / 459)
            np.testing.assert_allclose(desk["roi_landmarks"][11:13, 1], .4)
            self.assertEqual(desk["virtual_extension"], 99)
            self.assertEqual(detector_image.shape[:2], (459, 440))
            self.assertEqual(desk["exclusion"].shape, (360, 440))
            desk_roi = rgb[:, 80:520]
            np.testing.assert_array_equal(desk["official_rgb"][-1], desk_roi[-1])
            np.testing.assert_array_equal(desk["official_rgb"][0], desk_roi[0])
            padding = Mock()
            padding.unpad.side_effect = lambda image: image
            restored = conditioner.restore_scene(desk, Image.fromarray(desk["official_rgb"]), padding)
            np.testing.assert_array_equal(restored, desk_roi)

            points[13] = (.7, .68, 0., .9)
            normal = conditioner.prepare(rgb, points, "tshirt", parse=maps, target_sleeve="short_sleeve")
            self.assertTrue(body_context(points, 600, 360)["half_body_supported"])
            self.assertEqual(normal["virtual_extension"], 0)
            left, top, right, bottom = normal["roi"]
            self.assertLess(right - left, 440)
            np.testing.assert_array_equal(normal["official_rgb"], rgb[top:bottom, left:right])

    def test_edge_only_unpremultiply_is_byte_exact(self):
        alpha, channel = np.indices((256, 256), dtype=np.uint8)
        layer = np.stack((channel, channel[::-1], channel[:, ::-1], alpha), axis=-1)
        protected = np.linspace(0, 1, alpha.size, dtype=np.float32).reshape(alpha.shape)
        subsets = [layer, layer[::2, ::2], layer[[0, 1, 255, 255, 255, 255]]]
        for pixels in subsets:
            weights = protected[:pixels.shape[0], :pixels.shape[1]].copy()
            expected = encode_tracked_layer(pixels, weights, .73)
            actual = encode_tracked_layer(pixels, weights, .73, sparse=True)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])

    def test_short_sleeve_condition_protects_skin_face_and_chest(self):
        _,key,_=motion_fixture()
        h,w=key.alpha.shape
        points=key.points_k
        maps=np.zeros((6,h,w),np.float32)
        maps[4]=key.alpha
        maps[2,445:535,874:930]=.99
        maps[4,445:535,874:930]=0.
        keepout=np.zeros((h,w),bool)
        keepout[210:245,607:677]=True
        maps[4,205:245,607:677]=1.
        sleeves=localized_erasure(maps,points,keepout,"short_sleeve")
        self.assertGreater(sleeves[353:428,842:888].sum(),300)
        self.assertFalse(sleeves[460:510,891:919].any())
        self.assertFalse(sleeves[277:420,570:690].any())
        self.assertFalse(sleeves[205:245,607:677].any())
        self.assertFalse(sleeves[keepout].any())
        self.assertEqual(sleeve_type(Image.new("RGBA",(8,8),(1,2,3,255)),"tank_top"),"sleeveless")
        self.assertTrue(retained_sleeve(maps.transpose(1,2,0),sleeves))
        maps[4,sleeves]=0.
        maps[2,sleeves]=.9
        self.assertFalse(retained_sleeve(maps.transpose(1,2,0),sleeves))

    def test_sleeve_motion_avoids_stale_marker(self):
        rgb,key,marker=motion_fixture()
        pose=raised_pose(key.points_k,1.)
        key.articulation=SleeveGrid.from_keyframe(key.support,key.points_k,(1280,720),key.alpha,"long_sleeve")
        self.assertIsNotNone(key.articulation)
        key.compact_for_tracking(rgb,crop=True)
        mirror=LiveMirror(None,0,fast_tracking=True,pipelined=True)
        layer,(x,y,_,_)=mirror.warp(key,small_gray(rgb),1280,720,pose,residual=False)
        marker_pixels=(layer[...,0]>145)&(layer[...,1]<50)&(layer[...,3]>155)
        self.assertTrue(marker_pixels.any())
        yy,xx=np.nonzero(marker_pixels)
        expected=pose[13,:2]*[1280,720]+(marker-key.points_k[13,:2]*[1280,720]) @ rotate(-1.75).T
        self.assertLess(np.linalg.norm((np.median(xx)+x,np.median(yy)+y)-expected),42.)
        self.assertFalse(marker_pixels[int(marker[1])-y,int(marker[0])-x])

    def test_compact_layer_keeps_native_offsets_in_affine_and_fixed_maps(self):
        rgb,packed,_=motion_fixture()
        _,full,_=motion_fixture()
        packed.compact_for_tracking(rgb,crop=True)
        full.compact_for_tracking(rgb)
        self.assertEqual(packed.frame_shape,(720,1280))
        self.assertLess(packed.premultiplied_rgba.nbytes,full.premultiplied_rgba.nbytes/3)
        self.assertEqual(packed.support,full.support)
        xx, yy = np.meshgrid(np.arange(387,813,dtype=np.float32)+.37,np.arange(222,635,dtype=np.float32)+.6)
        actual, reference = packed.remap_layer(cv2.merge((xx,yy))), full.remap_layer(xx,yy)
        self.assertLessEqual(np.abs(actual.astype(np.int16)-reference).max(),2)
        self.assertGreaterEqual(cv2.PSNR(actual,reference),60.)
        transform = np.float32([[1,0,-366.375],[0,1,-220.25]])
        np.testing.assert_array_equal(packed.affine_layer(transform,(494,403)),full.affine_layer(transform,(494,403)))

    def test_raw_frame_renders_hd_without_queuing_a_new_keyframe(self):
        rgb,key,_=motion_fixture()
        renderer=Mock(experience_v70=True)
        tracker=LiveMirror(renderer,0,fast_tracking=True,pipelined=True)
        tracker.current=key.compact_for_tracking(rgb,crop=True)
        preview=cv2.resize(rgb,(320,180))
        maps=np.zeros((6,144,256),dtype=np.float32)
        maps[4]=1
        tracker.submit(preview,maps,key.points_k,2,frame_size=(1280,720),allow_keyframe=False)
        renderer.ready.assert_not_called()
        (layer,x,y),_=tracker.render(preview,maps,key.points_k,frame_size=(1280,720),compact=True)
        self.assertGreater(x,320)
        self.assertGreater(y,180)
        self.assertGreater(layer.shape[0],180)

    def test_neckline_alpha_support_excludes_face_and_unconfirmed_background(self):
        rgb = np.full((180, 200, 3), 225, np.uint8)
        old = np.zeros((180, 200, 6), np.float32)
        new = old.copy()
        old[45:110, 70:130, 5] = .30
        new[45:100, 70:130, 2] = .95
        old[75:87, 100:110, 2] = .72
        points = np.zeros((33, 4), np.float32)
        points[9:11] = ((.45,.32,0.,1.),(.55,.32,0.,1.))
        points[11:13] = ((.75,.55,0.,1.),(.25,.55,0.,1.))
        exclusion = np.zeros(rgb.shape[:2], bool)
        exclusion[75:90, 90:95] = True
        identity = exclusion.copy()
        old[75:90, 66:70, 0] = .85
        new[75:90, 66:70, 2] = .95
        exclusion[75:90, 66:70] = True
        identity[75, 69] = True
        support = neckline_alpha_support(rgb, old, new, points, exclusion, identity)
        self.assertTrue(support[80, 80])
        self.assertFalse(support[:68].any())
        self.assertFalse(support[80, 104])
        self.assertFalse(support[80, 140])
        self.assertTrue(support[80, 69])
        self.assertFalse(support[identity].any())

    def test_garment_finish_preserves_non_cloth_and_uses_one_gain(self):
        original = np.full((40, 60, 3), (165, 140, 130), np.uint8)
        generated = np.full_like(original, (131, 109, 93))
        generated[12:36, 18:42] = (52, 80, 112)
        generated[12:36, 30:42] = (90, 30, 60)
        generated[36:] = (15, 90, 210)
        alpha = np.ones(original.shape[:2], np.float32)
        old = np.zeros((*alpha.shape, 6), np.float32)
        new = old.copy()
        old[:12, :, 2] = new[:12, :, 2] = 1.
        old[12:36, 18:42, 4] = new[12:36, 18:42, 4] = 1.
        exclude = np.zeros(alpha.shape, bool)
        exclude[:4] = True
        result = garment_finish(original, generated, alpha, old, new, exclude, bottom_visible=False)
        np.testing.assert_array_equal(result[:12], generated[:12])
        np.testing.assert_array_equal(result[36:], generated[36:])
        np.testing.assert_array_equal(result[20, 20], np.rint(generated[20, 20] * 1.04))
        np.testing.assert_array_equal(result[20, 40], np.rint(generated[20, 40] * 1.04))
        self.assertFalse(alpha[exclude].any())

    def test_ten_frame_easing_and_hard_identity(self):
        rgb,key,_=motion_fixture()
        mirror=LiveMirror(Mock(experience_v70=True),0)
        mirror.current=key
        mirror.previous=key
        mirror.fade_frames=0
        fractions=[mirror.prepare_render(key.alpha.shape,key.points_k).blend for _ in range(10)]
        self.assertAlmostEqual(fractions[0],.0244717)
        self.assertEqual(fractions[-1],1.)
        self.assertIsNone(mirror.previous)
        alpha=np.ones((20,30),np.float32)
        old=np.zeros((20,30,6),np.float32)
        new=old.copy()
        new[...,4]=1
        exclude=np.zeros((20,30),bool)
        exclude[:4,10:20]=True
        garment_finish(rgb[:20,:30],rgb[:20,:30],alpha,old,new,exclude,bottom_visible=True)
        self.assertEqual(alpha[exclude].max(),0.)


if __name__=="__main__":
    unittest.main()
