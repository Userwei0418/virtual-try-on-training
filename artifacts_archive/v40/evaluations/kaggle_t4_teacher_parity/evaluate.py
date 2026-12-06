from collections import Counter
from pathlib import Path
import json
import math

import cv2
import lpips
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity
import torch

from training.archive import read_lines, sha256, write_json
from training.real_sources_v31 import SemanticParser
from training.teacher_v31 import teacher_masks

ROOT = Path('.cache/kaggle-t4-parity')
OUTPUT = ROOT/'output'
ARCHIVE = Path('artifacts_archive/v30')
BASE = json.loads((ROOT/'baseline.json').read_text())
RUN = json.loads((OUTPUT/'metrics.json').read_text())
MODES = [mode for mode in ('fp16','fp32') if RUN['modes'].get(mode,{}).get('outputs',0)]


def rgb(path):
    with Image.open(path) as asset:
        return np.array(asset.convert('RGB'))


def psnr(delta, mask=None):
    values = delta if mask is None else delta[mask]
    if not values.size:
        return None
    return float(-10 * math.log10(max(1e-10, np.square(values).mean())))


def laplace_delta(first, second, box):
    sample = np.s_[box[1]:box[3],box[0]:box[2]]
    return float(np.abs(cv2.Laplacian(first[sample], cv2.CV_32F)-cv2.Laplacian(second[sample], cv2.CV_32F)).mean())


def lpips_input(raw):
    resized = cv2.resize(raw, (288,432), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized).permute(2, 0, 1).to(torch.float32)[None] / 127.5 - 1


@torch.inference_mode()
def evaluate():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    assert sha256(ARCHIVE/'MANIFEST.json') == BASE['v30_manifest_sha256']
    assert sha256(ARCHIVE/'datasets/dataset_manifest_v31_real.jsonl') == BASE['v31_dataset_manifest_sha256']
    parser = SemanticParser()
    perceptual = lpips.LPIPS(net='vgg').cpu().eval()
    sample_reports = []
    refs = {}
    for row in BASE['samples']:
        key = row['sample_id']
        assets = ROOT/'reference'/key
        person, teacher = rgb(assets/'person.png'), rgb(assets/'teacher.png')
        refs[key] = {'Input': person, 'A100 BF16': teacher}
        mask_image = assets/'fabric.png'
        garment = cv2.dilate((np.array(Image.open(mask_image).convert('L')) > 127).astype(np.uint8),
                             np.ones((7,7),np.uint8)) > 0 if mask_image.is_file() else None
        test = {'sample_id':key,'seed':row['seed'],'a100_bf16_accepted':row['accepted'],'a100_reasons':row['qc_reasons'],'modes':{}}
        pose = np.load(assets/'pose33.npy',allow_pickle=False) if (assets/'pose33.npy').is_file() else None
        prior_ink = np.array(Image.open(assets/'logo.png').convert('L'))>127 if (assets/'logo.png').is_file() else None
        with np.load(assets/'parse6.npz',allow_pickle=False) as blob:
            original_parse=blob['probability'].astype(np.float32)/255
        baseline_in=lpips_input(teacher)
        for mode in MODES:
            dest=OUTPUT/mode/(key+'.png')
            if not dest.is_file():
                continue
            archived = next(r for device in RUN['modes'][mode]['devices'] for r in device['outputs'] if r['sample_id']==key)
            assert sha256(dest)==archived['sha256'] and archived['seed']==row['seed']
            t4=rgb(dest)
            assert t4.shape==teacher.shape
            refs[key][f'T4 {mode.upper()}'] = t4
            delta=(t4.astype(np.float32)-teacher.astype(np.float32))/255
            errors, qc_metrics, new_masks=teacher_masks(person,t4,pose,original_parse,parser(t4))
            ink = new_masks['logo'] > .5 if new_masks is not None else None
            union = np.count_nonzero(prior_ink | ink) if prior_ink is not None and ink is not None else 0
            test['modes'][mode] = {
                'global_psnr_db':psnr(delta),'cloth_psnr_db':psnr(delta,garment) if garment is not None else None,
                'ssim':float(structural_similarity(t4,teacher,channel_axis=-1,data_range=255)),
                'lpips_vgg_288x432':float(perceptual(baseline_in,lpips_input(t4)).item()),
                'a100_mask_logo_iou':float(np.count_nonzero(prior_ink & ink)/union) if union else None,
                'accepted_by_current_qc':not errors,'qc_reasons':errors,'qc_metrics':qc_metrics,
            }
        sample_reports.append(test)
    summary = {}
    for mode in MODES:
        pairs=[s for s in sample_reports if mode in s['modes']]
        match=[s for s in pairs if s['a100_bf16_accepted']]
        keys=('global_psnr_db','cloth_psnr_db','ssim','lpips_vgg_288x432','a100_mask_logo_iou')
        def means(group):
            return {k:float(np.mean(values)) for k in keys if (values:=[s['modes'][mode][k] for s in group if s['modes'][mode][k] is not None])}
        timings=RUN['modes'][mode]
        all_batches=[record for worker in timings['devices'] for record in worker['batches']]
        summary[mode]={
            'matched_pairs':len(pairs),'mean_all':means(pairs),'mean_a100_qc_pass_subset':means(match),
            'accepted_current_qc':sum(s['modes'][mode]['accepted_by_current_qc'] for s in pairs),
            'accepted_in_a100_qc_pass_subset':sum(s['modes'][mode]['accepted_by_current_qc'] for s in match),
            'rejections':dict(Counter(reason for s in pairs for reason in s['modes'][mode]['qc_reasons'])),
            'warm_dual_seconds':timings['warm_dual_wall_seconds'],'warm_dual_images_per_minute':timings['dual_images_per_minute'],
            'per_gpu_peak_allocated_mib_max':max((r['peak_allocated_mib'] for r in all_batches),default=None),
            'per_gpu_peak_reserved_mib_max':max((r['peak_reserved_mib'] for r in all_batches),default=None),
            'real_batch_sizes':sorted({b['size'] for b in all_batches}),
            'seconds_per_batch_by_gpu':[[r['seconds'] for r in worker['batches']] for worker in timings['devices']],
        }
    labels=['Input','A100 BF16',*(f'T4 {mode.upper()}' for mode in MODES)]
    font=ImageFont.load_default(size=17)
    for i in range(0,len(sample_reports),4):
        group=sample_reports[i:i+4]
        width, height=232,348
        sheet=Image.new('RGB',(len(labels)*width+20,(height+36)*len(group)+45),'#171b1e')
        draw=ImageDraw.Draw(sheet)
        for col,name in enumerate(labels):
            draw.text((10+col*width,10),name,fill='white',font=font)
        for index,entry in enumerate(group):
            y=42+index*(height+36)
            key=entry['sample_id']
            draw.text((10,y),f'{i+index+1:02}  {key}   '+('A100 QC pass' if entry['a100_bf16_accepted'] else 'A100 QC reject'),fill='white',font=font)
            for col,label in enumerate(labels):
                if label in refs[key]:
                    tile=ImageOps.fit(Image.fromarray(refs[key][label]),(width,height),method=Image.Resampling.LANCZOS)
                    sheet.paste(tile,(10+col*width,y+24))
        sheet.save(ROOT/f'comparison-{i//4+1}.jpg',quality=94)
    report={'checkpoint_sha256_unchanged':True,'scope':'Eight paired photos. VGG LPIPS uses 288x432 pixels. SSIM and PSNR use the actual 576x864 images.',
            'a100':{k:BASE[k] for k in ('a100_step','a100_elapsed_batch_seconds','a100_batch_size','a100_log_scope')},
            'kaggle':{k:RUN[k] for k in ('torch','cuda','devices','native_bf16','scope','revision','weight_sha256')},
            'summary':summary,'samples':sample_reports}
    write_json(ROOT/'quality_comparison.json', report)
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
