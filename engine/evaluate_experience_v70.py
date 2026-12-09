"""Build the V7.0-A visual comparisons using only dev and public fixtures."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from engine.bench_m5_v61 import DEV, FAST_ADAPTER, rgb_file
from engine.livemirror_engine import KeyframeRenderer, body_context
from engine.realtime_server import GARMENT
from training.archive import sha256, write_json
from training.garment_shape_v60 import structured_old_clothes
from training.real_sources_v31 import SemanticParser
from training.teacher_factory import PoseReader

BASELINE = Path(".cache/v613/int8-eager-gpu")


def composite(rgb, key):
    return np.rint(key.premultiplied*255 + rgb * (1-key.alpha[...,None])).clip(0,255).astype(np.uint8)


def sheet(path, rows, headings, *, tile=(320, 210)):
    width,height=tile
    card=Image.new("RGB",(width*len(headings),(height+24)*len(rows)+28),"#edf0ee")
    draw=ImageDraw.Draw(card)
    for column,title in enumerate(headings):
        draw.text((column*width+9,7),title,fill="#151515")
    for i,(label,images) in enumerate(rows):
        row=i*(height+24)+28
        draw.text((9,row+3),label,fill="#151515")
        for j, pixels in enumerate(images):
            pane=Image.fromarray(pixels)
            pane.thumbnail(tile,Image.Resampling.LANCZOS)
            card.paste(pane,(j*width+(width-pane.width)//2,row+19+(height-pane.height)//2))
    card.save(path,quality=94)


def capture_frame(path, pose):
    camera=cv2.VideoCapture(str(path))
    selected = None
    best = -1.
    try:
        for i in range(36):
            ok,bgr=camera.read()
            if not ok:
                break
            if i % 4:
                continue
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            points=pose(rgb)
            if points is not None and body_context(points,rgb.shape[1],rgb.shape[0])["half_body_supported"]:
                score = abs(float(points[11,0]-points[12,0])) * (1.-min(.6, abs(float(points[11,2]-points[12,2]))))
                if score > best:
                    selected, best = (rgb,points), score
    finally:
        camera.release()
    if selected is not None:
        return selected
    raise RuntimeError("No suitable half-body pose in the public benchmark clip")


def desk_capture(rgb, points):
    h,w=rgb.shape[:2]
    context=body_context(points,w,h)
    span=context["shoulder_span_px"]
    shoulder=context["shoulder_y_px"]
    elbow_rows=points[13:15,1]*h
    cut=int(min(h,shoulder+span*.75,min(elbow_rows)-2))
    if cut < shoulder + .50*span:
        return None
    crop=rgb[:cut].copy()
    pose=points.copy()
    pose[:,1]*=h/cut
    offscreen=(pose[:,1] < 0) | (pose[:,1] > 1)
    pose[offscreen,3]=0
    return crop,pose


def details(path, source, before, after, points, alpha, *, prior=None, revision="V7.0-A.3", prior_revision="V7.0-A.2"):
    h,w=source.shape[:2]
    xy=points[:,:2]*np.float32((w,h))
    center=xy[11:13].mean(0)
    span=np.linalg.norm(xy[11]-xy[12])
    red,green,blue=after.astype(np.int16).transpose(2,0,1)
    mark=(red>=135)&(red-green>=35)&(red-blue>=28)&(alpha>.45)
    yy,xx=np.ogrid[:h,:w]
    mark &= ((np.abs(xx-center[0]) < .37*span) & (yy >= center[1]+.14*span) & (yy < center[1]+.87*span))
    mm_y,mm_x=np.nonzero(mark)
    mark_point=(float(np.median(mm_x)),float(np.median(mm_y))) if mm_x.size >= 20 else center+(0,.53*span)
    edge_y = int(np.clip(center[1]+.28*span,0,h-1))
    edge_cols=np.flatnonzero(alpha[edge_y] > .45)
    edge=(float(edge_cols[-1]), edge_y) if edge_cols.size else xy[11]
    hem_y = min(h - .18 * span, center[1] + 1.55 * span)
    stops=(("Neckline", center-(0,.18*span)),("Chest texture / print",mark_point),("Sleeve edge",edge),
           ("Waist and hem", (center[0],hem_y)))
    images = (source, before, after)
    headings = ("Source detail","V6 576x320 enlarged",f"{revision} native 1280x720")
    if prior is not None:
        images = (source,before,prior,after)
        headings = (*headings[:2],f"{prior_revision} native 1280x720",headings[-1])
    rows=[("Full 720p frame",images)]
    scores={}
    for name,(x,y) in stops:
        dx,dy=max(18,round(.27*span)),max(18,round(.18*span))
        left,right=sorted((max(0,round(x)-dx),min(w,round(x)+dx)))
        top,bottom=sorted((max(0,round(y)-dy),min(h,round(y)+dy)))
        regions=[image[top:bottom,left:right] for image in images]
        rows.append((name,[cv2.resize(image,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST) for image in regions]))
        scores[name]=[float(cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),cv2.CV_32F).var())
                      for image in (regions[1],regions[-1])]
    sheet(path,rows,headings)
    return scores


def framing_metrics(case, padding, canvas_width):
    left, _, right, _ = case["roi"]
    pads = padding.pad_fn.padding_mem
    canvas_content_width = canvas_width - pads[0] - pads[2]
    return {"roi": case["roi"], "virtual_extension_px": case["virtual_extension"],
            "canvas_padding_ltrb": pads, "canvas_shoulder_span_px":
                float(case["framing"]["shoulder_span_px"] * canvas_content_width / (right - left))}


@torch.inference_mode()
def evaluate(output, clip, only=None, with_hd=False, hd_reference=None, camera_only=False, *,
             adapter=FAST_ADAPTER, cache_limit_mib=128, revision="V7.0-A.3", prior_revision="V7.0-A.2"):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=True)
    renderer=KeyframeRenderer(".cache/v4-fashn-weights",adapter,".cache/fashn-src/src/fashn_vton",GARMENT,
        shape=(576,384),steps=3,device="mlx",hybrid_official=True,mlx_cache_limit_mib=cache_limit_mib,mlx_rope_scale=1.5,
        mlx_options={"layout":True,"quantize":True,"detector_compute":"gpu","yield_blocks":4,"yield_sleep_ms":1.},
        experience_v70=True)
    parser=renderer.semantic_parser=SemanticParser()
    rows=[]
    rendered={}
    report={"adapter_sha256":sha256(adapter),"fixture":clip.name,"fixture_sha256":sha256(clip),"dev":rows}
    try:
        renderer.warm_local()
        condition={}
        prepare=renderer.net.hybrid.prepare
        generate = renderer.net.generate_hybrid
        generated = None

        def inspect(*args, **kwargs):
            value=prepare(*args,**kwargs)
            condition.clear()
            condition.update(value)
            return value

        renderer.net.hybrid.prepare=inspect

        def inspect_generated(*args, **kwargs):
            nonlocal generated
            generated = generate(*args, **kwargs)
            return generated

        renderer.net.generate_hybrid = inspect_generated
        for n in (() if camera_only else (only or range(1,19))):
            name=f"dev-{n:02d}"
            item=DEV/name
            data=json.loads((item/"inputs.json").read_text())
            rgb=rgb_file(item/"wider-source.png")
            points=np.load(item/"source-pose33.npy",allow_pickle=False)
            renderer.garment_category=lambda _: data["garment_category"]
            key=renderer.make(rgb,parser(rgb),points,data["seed"],n,garment=(data["garment_id"],item/"garment.png"))
            result=composite(rgb,key)
            before=rgb_file(BASELINE/name/"student.png")
            x,y,r,b=condition["roi"]
            sleeve_mask=condition["sleeve_erasure"]
            old,new=rgb[y:b,x:r],result[y:b,x:r]
            old_match=structured_old_clothes(old,before[y:b,x:r],sleeve_mask)
            new_match=structured_old_clothes(old,new,sleeve_mask)
            row={"name":name,"category":data["garment_category"],"erasure_pixels":condition["condition_erasure_pixels"],
                 "sleeve_erasure_pixels":int(sleeve_mask.sum()),"old_sleeve_match":[old_match,new_match],
                 "face_alpha":key.face_alpha,"sleeve_fallback":key.sleeve_fallback,
                 "sample_ms":key.sample_ms,"keyframe_ms":key.elapsed_ms}
            rows.append(row)
            if n in (2,5,16,18):
                with Image.open(item/"garment.png") as garment:
                    cloth=np.array(garment.convert("RGB"))
                rendered[n]=(f"{name}  {data['garment_category']}",(rgb,cloth,before,result))
            Image.fromarray(result).save((output/name).with_suffix(".jpg"),quality=92)
            write_json(output/"progress.json",report)
            print(name,row,flush=True)

        if only and not with_hd:
            write_json(output/"targeted-quality.json", report)
            return
        prior = None
        if hd_reference is None:
            rgb,points=capture_frame(clip,PoseReader())
            renderer.experience_v70=False
            tiny=cv2.resize(rgb,(576,320),interpolation=cv2.INTER_AREA)
            before=renderer.make(tiny,parser(tiny),points,90210,0)
            enlarged=cv2.resize(composite(tiny,before),rgb.shape[:2][::-1],interpolation=cv2.INTER_LINEAR)
            renderer.experience_v70=True
        else:
            with np.load(hd_reference,allow_pickle=False) as reference:
                rgb,points,enlarged,prior=(reference[name] for name in ("rgb","points","old","new"))
        h,w=rgb.shape[:2]
        after=renderer.make(rgb,parser(rgb),points,90210,1)
        high=composite(rgb,after)
        np.savez(output/"hd-source-layers.npz",rgb=rgb,old=enlarged,new=high,points=points,alpha=after.alpha)
        report["detail_laplacian_variance"]=details(output/"hd-details.jpg",rgb,enlarged,high,points,after.alpha,
                                                   prior=prior, revision=revision, prior_revision=prior_revision)
        if rendered:
            sheet(output/"old-sleeves.jpg",list(rendered.values()),("Source","Garment","V6","V7"))
        _, _, hd_pad = renderer.net.hybrid.scene_canvas(condition, renderer.shape)
        report["hd"]={"size":[w,h],"face_alpha":after.face_alpha,"legacy_input":[576,320],
                      **framing_metrics(condition, hd_pad, renderer.shape[1])}
        if prior is not None:
            xy = points[11:13,:2] * np.float32((w,h))
            mid = xy.mean(0)
            span = np.linalg.norm(xy[0]-xy[1])
            y,x = np.ogrid[:h,:w]
            lower_torso = (y >= mid[1]+1.38*span) & (np.abs(x-mid[0]) <= .57*span)
            def cobalt(image):
                r,g,b=image.astype(np.int16).transpose(2,0,1)
                return (b-r >= 48) & (b-g >= 26)
            source_strip = lower_torso & cobalt(rgb)
            report["hd"]["source_blue_hem_pixels"] = {
                "v6":int((source_strip & cobalt(enlarged)).sum()),
                prior_revision:int((source_strip & cobalt(prior)).sum()),
                revision:int((source_strip & cobalt(high)).sum())}

        desk=desk_capture(rgb,points)
        if desk is None:
            sample=DEV/"dev-05"
            desktop=rgb_file(sample/"wider-source.png")
            desk=desk_capture(desktop,np.load(sample/"source-pose33.npy",allow_pickle=False))
        if desk is None:
            raise RuntimeError("Desktop crop had insufficient torso depth")
        crop,crop_points=desk
        key=renderer.make(crop,parser(crop),crop_points,90210,2)
        scene, _, desk_pad = renderer.net.hybrid.scene_canvas(condition, renderer.shape)
        desk_out = composite(crop,key)
        left, top, right, bottom = condition["roi"]
        raw_frame = crop.copy()
        raw_frame[top:bottom, left:right] = generated
        context = body_context(crop_points,crop.shape[1],crop.shape[0])
        y, x = np.ogrid[:crop.shape[0], :crop.shape[1]]
        span = context["shoulder_span_px"]
        sy = context["shoulder_y_px"]
        cx = crop_points[11:13,0].mean() * crop.shape[1]
        neck = (abs(x-cx) < .40*span) & (y >= sy-.44*span) & (y <= sy+.04*span)
        pale = neck & (crop.min(axis=2) > 160) & (np.ptp(crop,axis=2) < 42)
        raw_pale = pale & (raw_frame.min(axis=2) > 160) & (np.ptp(raw_frame,axis=2) < 42)
        pale_remaining = pale & (desk_out.min(axis=2) > 160) & (np.ptp(desk_out,axis=2) < 42)
        report["desk"]={**context,"face_alpha":key.face_alpha,**framing_metrics(condition, desk_pad, renderer.shape[1]),
                        "bottom_alpha_pixels":int((key.alpha[-1] > .2).sum()),"keyframe_ms":key.elapsed_ms,
                        "source_pale_neck_pixels":int(pale.sum()),"raw_pale_neck_pixels":int(raw_pale.sum()),
                        "retained_pale_neck_pixels":int(pale_remaining.sum())}
        sheet(output/"desktop-chest-up.jpg",[("Elbows cropped",(crop,scene,raw_frame,desk_out))],
              ("Input","Wide centered canvas","Raw generated ROI",f"{revision} composite"))
        write_json(output/"model-quality.json",report)
        print("HD/Desktop",report["hd"],report["desk"],flush=True)
    finally:
        renderer.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--clip",type=Path,default=Path(".cache/v60/local-serving/half-body-flow-720p.y4m"))
    ap.add_argument("--only",type=int,nargs="+",choices=range(1,19),help="Refresh selected dev cases")
    ap.add_argument("--with-hd",action="store_true",help="Include camera-resolution and desktop checks with --only")
    ap.add_argument("--hd-reference",type=Path,help="Reuse the pinned public fixture and V6 render")
    ap.add_argument("--camera-only",action="store_true",help="Refresh only the HD and desktop comparisons")
    ap.add_argument("--adapter", type=Path, default=FAST_ADAPTER)
    ap.add_argument("--cache-limit-mib", type=int, default=128)
    ap.add_argument("--revision", default="V7.0-A.3")
    ap.add_argument("--prior-revision", default="V7.0-A.2")
    args=ap.parse_args()
    evaluate(args.output,args.clip,args.only,args.with_hd,args.hd_reference,args.camera_only,
             adapter=args.adapter, cache_limit_mib=args.cache_limit_mib,
             revision=args.revision,prior_revision=args.prior_revision)
