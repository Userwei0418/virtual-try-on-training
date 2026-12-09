import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image

from engine.articulated_v70 import SleeveGrid
from engine.livemirror_engine import Keyframe, LiveMirror, body_context, small_gray
from engine.realtime_v30 import HD_ROI, LIVEMIRROR_HD_PROTO, MAGIC, REQUEST, decode_request
from training.experience_v70 import BottomAlignedCanvas, garment_finish, localized_erasure, retained_sleeve, sleeve_type


def hd_packet(rgb, box):
    h,w=rgb.shape[:2]
    x,y,r,b=box
    context=(160,90) if w>=h else (90,160)
    crop=rgb[y:b,x:r]
    def encode(image):
        return cv2.imencode(".jpg",cv2.cvtColor(image,cv2.COLOR_RGB2BGR))[1].tobytes()
    background=encode(cv2.resize(rgb,context)) if box!=(0,0,w,h) else b""
    image=encode(crop)
    return (REQUEST.pack(MAGIC,4,2,w,h,1,1.) + bytes(33*16) +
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
            packet=hd_packet(rgb,(96,44,422,324))
            *_,pixels,pose,parse=decode_request(packet,LIVEMIRROR_HD_PROTO)
            self.assertEqual(pixels.shape,rgb.shape)
            np.testing.assert_allclose(pixels[80,135],(231,42,67),atol=2)
            np.testing.assert_allclose(pixels[10,14],(0,0,0),atol=2)
            self.assertIsNone(pose)
            corrupt=bytearray(packet)
            corrupt[552:554]=b"\xff\xff"
            with self.assertRaises(ValueError):
                decode_request(corrupt,LIVEMIRROR_HD_PROTO)

    def test_desktop_pose_and_bottom_padding(self):
        points=np.zeros((33,4),np.float32)
        points[11]=(.64,.50,0,.8)
        points[12]=(.36,.50,0,.8)
        framing=body_context(points,1280,720)
        self.assertTrue(framing["chest_up_supported"])
        self.assertFalse(framing["half_body_supported"])
        canvas=BottomAlignedCanvas(lambda image,interpolation: image,(10,10))
        rgb=np.full((4,6,3),180,dtype=np.uint8)
        padded=canvas.put(rgb,remember=True)
        self.assertTrue((padded[0]==0).all())
        self.assertTrue((padded[-1,2:8]==180).all())
        np.testing.assert_array_equal(np.array(canvas.unpad(Image.fromarray(padded))),rgb)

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
        sleeves,collar=localized_erasure(maps,points,keepout,"short_sleeve","tshirt")
        self.assertGreater(sleeves[353:428,842:888].sum(),300)
        self.assertFalse(sleeves[460:510,891:919].any())
        self.assertFalse(sleeves[277:420,570:690].any())
        self.assertFalse((sleeves|collar)[keepout].any())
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
        key.compact_for_tracking(rgb)
        mirror=LiveMirror(None,0,fast_tracking=True,pipelined=True)
        layer,(x,y,_,_)=mirror.warp(key,small_gray(rgb),1280,720,pose,residual=False)
        marker_pixels=(layer[...,0]>145)&(layer[...,1]<50)&(layer[...,3]>155)
        self.assertTrue(marker_pixels.any())
        yy,xx=np.nonzero(marker_pixels)
        expected=pose[13,:2]*[1280,720]+(marker-key.points_k[13,:2]*[1280,720]) @ rotate(-1.75).T
        self.assertLess(np.linalg.norm((np.median(xx)+x,np.median(yy)+y)-expected),42.)
        self.assertFalse(marker_pixels[int(marker[1])-y,int(marker[0])-x])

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
