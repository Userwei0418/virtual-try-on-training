"""Conservative pose-aligned garment shape measurements for v6 Teacher QC."""

import cv2
import numpy as np


def sample_mask(maps, locations, radius):
    width, height = maps.shape[1], maps.shape[0]
    patches = []
    for x, y in np.rint(locations).astype(int):
        if x-radius < 0 or y-radius < 0 or x+radius >= width or y+radius >= height:
            continue
        patches.append(maps[y-radius:y+radius+1, x-radius:x+radius+1].mean(axis=(0, 1)))
    return np.asarray(patches).reshape(-1, maps.shape[-1])


def garment_shape(case, target, category):
    """Return visible sleeve/neck evidence. Pose or mask ambiguity requires review."""
    left, top, right, bottom = case["roi"]
    maps = target[top:bottom, left:right]
    points = case["roi_landmarks"]
    width, height = right-left, bottom-top
    coords = points[:, :2] * [width-1, height-1]
    shoulders = coords[11:13]
    center = shoulders.mean(axis=0)
    span = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    evidence = {"forearms": [], "upper_arms": [], "neck_profile": [], "neckline_review_required": True}
    if span < 20 or points[11:13, 3].min() < .45:
        return evidence
    radius = max(2, round(.021 * span))
    for shoulder, elbow, wrist in ((11, 13, 15), (12, 14, 16)):
        sign = np.sign(coords[shoulder, 0] - center[0])
        for joint_a, joint_b, field in ((shoulder, elbow, "upper_arms"), (elbow, wrist, "forearms")):
            a, b = coords[joint_a], coords[joint_b]
            if min(points[joint_a, 3], points[joint_b, 3]) < .45 or np.linalg.norm(b-a) < .18*span:
                continue
            centers = a + np.linspace(.26, .83, 9)[:, None] * (b-a)
            centers = centers[(centers[:, 0]-center[0])*sign >= .43*span]
            localized = sample_mask(maps, centers, radius)
            if len(localized) >= 5:
                evidence[field].append({"skin": float(localized[:, 2].mean()), "clothes": float(localized[:, 4].mean()),
                                        "samples": len(localized)})

    if abs(shoulders[0, 1] - shoulders[1, 1]) <= .24*span:
        for depth in (.10, .18, .26, .34, .42):
            row_y = center[1] + depth*span
            center_locations = np.column_stack((center[0] + span*np.linspace(-.09, .09, 5), [row_y]*5))
            sides = sample_mask(maps, ((center[0]-.28*span, row_y), (center[0]+.28*span, row_y)), radius)
            middle = sample_mask(maps, center_locations, radius)
            if len(sides) == 2 and len(middle) == 5 and sides[:, 4].min() >= .52:
                evidence["neck_profile"].append({"depth": depth, "skin": float(middle[:, 2].mean()),
                                                 "clothes": float(middle[:, 4].mean())})

    reasons = []
    if category == "tank_top" and any(arm["clothes"] >= .78 for arm in evidence["upper_arms"]):
        reasons.append("sleeve_type_mismatch")
    if category in ("long_sleeve_tee", "hoodie_sweatshirt") and any(
            arm["skin"] >= .65 and arm["clothes"] <= .22 for arm in evidence["upper_arms"]):
        reasons.append("sleeve_type_mismatch")
    deep = [row for row in evidence["neck_profile"] if row["depth"] >= .34 and row["skin"] >= .62 and row["clothes"] <= .20]
    if category in ("hoodie_sweatshirt", "polo") and len(deep) == 2:
        reasons.append("neckline_open_too_deep")
    evidence["strong_mismatch_reasons"] = reasons
    # Six-class masks do not resolve collars, folds, straps, or V versus scoop.
    # Preserve the evidence even when no confident automatic rejection exists.
    return evidence


def structured_old_clothes(original, output, old_clothes):
    """Corroborate color matches by measuring old details at the original positions."""
    if not old_clothes.any():
        return None
    original_gray, output_gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
                                  for image in (original, output)]
    old_detail = original_gray - cv2.GaussianBlur(original_gray, (0, 0), 2.)
    new_detail = output_gray - cv2.GaussianBlur(output_gray, (0, 0), 2.)
    color_delta = cv2.absdiff(original, output).max(axis=2)
    exact = color_delta <= 5
    structured = (np.abs(old_detail) >= 6.) & (np.abs(old_detail-new_detail) <= 2.5) & (color_delta <= 18)
    # Require local support so isolated same-colored weave pixels do not count.
    match = old_clothes & (exact | structured)
    nearby = cv2.boxFilter(match.astype(np.float32), -1, (7, 7), normalize=True)
    return float((match & (nearby >= .48)).sum() / old_clothes.sum())
