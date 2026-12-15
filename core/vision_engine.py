import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def get_font(size=18):
    for p in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_cn_text(img_bgr, text, xy, color_rgb=(255, 255, 255), size=16, bg_rgb=None):
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = get_font(size)
    if bg_rgb is not None:
        bbox = draw.textbbox(xy, text, font=font)
        pad = 3
        draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=bg_rgb)
    draw.text(xy, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def load_video_frames(path, target_w=560, max_frames=2400):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        sc = target_w / float(w)
        new_h = int(round(h * sc))
        frames.append(cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 5:
        raise ValueError("视频帧数过少，无法分析")
    return np.array(frames, dtype=np.uint8), float(fps)


def robust_bg(frames):
    step = max(1, len(frames) // 35)
    return np.percentile(frames[::step], 5, axis=0).astype(np.uint8)


def get_largest_led_cluster_mask(vfull_gray, thresh=40, ref_area=None, top_k=1):
    """
    Identify the primary LED panel cluster while rejecting stray specular glare blobs.
    When ref_area is provided, prefers clusters whose area & gradient richness match the template.
    If top_k > 1, returns a list of candidate masks ordered by likelihood.
    """
    bw = (vfull_gray > thresh).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    # Adaptive closing kernel (~13% of image width, min 55px) so zoomed/sparse LED panels never split in half
    close_sz = max(55, int(round(vfull_gray.shape[1] * 0.135))) | 1
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_sz, close_sz))
    grouped = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    if num <= 1:
        full = np.ones_like(vfull_gray, dtype=np.uint8)
        return [full] if top_k > 1 else full

    # Compute crisp edge energy (real LEDs have sharp dense edges; diffuse lamp glare is smooth)
    gx = cv2.Sobel(vfull_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(vfull_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (24, 24))

    scored = []
    for c in range(1, num):
        comp_mask = (labels == c)
        area = float(stats[c, cv2.CC_STAT_AREA])
        lit_px = float(((bw > 0) & comp_mask).sum())
        if lit_px < 10:
            continue
        edge_energy = float(grad_mag[comp_mask].mean())
        # Penalize giant diffuse glare blobs that cover >65% of the frame with low edge sharpness
        frame_frac = area / float(max(1, vfull_gray.shape[0] * vfull_gray.shape[1]))
        glare_pen = 0.25 if (frame_frac > 0.55 and edge_energy < 14.0) else 1.0
        if ref_area and ref_area > 0:
            # Prefer cluster area close to expected template cluster area (allowing 0.5x~2.0x scale)
            ratio = area / float(ref_area)
            size_sim = 1.0 / (1.0 + abs(np.log(max(0.15, min(6.0, ratio)))))
            score = size_sim * (0.4 + 0.6 * min(1.5, edge_energy / 18.0)) * glare_pen
        else:
            score = area * (0.35 + 0.65 * min(1.5, edge_energy / 18.0)) * glare_pen
        scored.append((score, c))

    if not scored:
        full = np.ones_like(vfull_gray, dtype=np.uint8)
        return [full] if top_k > 1 else full

    scored.sort(key=lambda x: x[0], reverse=True)
    if top_k <= 1:
        best_c = scored[0][1]
        return cv2.dilate((labels == best_c).astype(np.uint8), k_pad)

    return [cv2.dilate((labels == c).astype(np.uint8), k_pad) for _, c in scored[:top_k]]


def compute_ambient_compensated_diff(frames, bg):
    """
    Subtract static background with per-frame scalar ambient-light compensation
    so overhead lighting flicker / dimming on non-dark panels doesn't drown LEDs or trigger glare.
    """
    raw_i16 = frames.astype(np.int16)
    bg_i16 = bg.astype(np.int16)
    if float(bg.mean()) > 25.0 and len(frames) > 0:
        # Estimate global ambient drift from median pixel delta (unaffected by small LED area)
        deltas = raw_i16 - bg_i16[None, :, :, :]
        # Subsample spatially for speed (<2ms for 300 frames)
        sub = deltas[:, ::8, ::8, :]
        shifts = np.median(sub.reshape(len(frames), -1), axis=1).astype(np.int16)
        shifts = np.clip(shifts, -35, 35)
        adj = deltas - shifts[:, None, None, None]
        return np.clip(adj, 0, 255).astype(np.uint8)
    return np.clip(raw_i16 - bg_i16[None, :, :, :], 0, 255).astype(np.uint8)


def auto_lit_threshold(diff_frames, bg_frame):
    """Automatically adapt threshold for darkbox vs non-dark glossy film scenes."""
    bg_mean = float(bg_frame.mean())
    vfull = diff_frames.max(axis=0).max(axis=2)
    peak = float(np.percentile(vfull, 99.8))
    if bg_mean > 35.0:
        # Non-dark / ambient / plastic film scene -> higher threshold to reject specular reflections
        return int(max(55, min(95, peak * 0.45)))
    return int(max(34, min(55, peak * 0.22)))


def extract_stable_steps(diff_frames, fps, lit_thresh=38, min_lit_px=12):
    n = len(diff_frames)
    gray_max = diff_frames.max(axis=3)
    masks = gray_max > lit_thresh

    transitions = [0]
    for i in range(1, n):
        m0, m1 = masks[i - 1], masks[i]
        a0, a1 = int(m0.sum()), int(m1.sum())
        if a0 < min_lit_px and a1 < min_lit_px:
            continue
        if (a0 < min_lit_px) != (a1 < min_lit_px):
            transitions.append(i)
            continue
        inter = int(np.logical_and(m0, m1).sum())
        union = int(np.logical_or(m0, m1).sum()) + 1e-6
        if (inter / union) < 0.72:
            transitions.append(i)
            continue
        if inter > 0:
            c0 = diff_frames[i - 1][m0 & m1].mean(axis=0)
            c1 = diff_frames[i][m0 & m1].mean(axis=0)
            n0 = c0 / (np.linalg.norm(c0) + 1e-6)
            n1 = c1 / (np.linalg.norm(c1) + 1e-6)
            if np.linalg.norm(n0 - n1) > 0.28:
                transitions.append(i)
    transitions.append(n)

    min_frames = max(2, int(round(fps * 0.05)))
    raw_steps = []
    for k in range(len(transitions) - 1):
        s, e = transitions[k], transitions[k + 1]
        length = e - s
        if length < min_frames:
            continue
        trim = 1 if length >= 4 else 0
        sub = diff_frames[s + trim : e - trim]
        med = np.median(sub, axis=0).astype(np.uint8)
        m = (med.max(axis=2) > lit_thresh).astype(np.uint8)
        area = int(m.sum())
        if area < min_lit_px:
            continue
        raw_steps.append({
            "start": s,
            "end": e,
            "dur_s": round(length / fps, 3),
            "img": med,
            "mask": m,
            "area": area,
        })

    merged = []
    for st in raw_steps:
        if not merged:
            merged.append(st)
            continue
        prev = merged[-1]
        inter = np.logical_and(prev["mask"] > 0, st["mask"] > 0).sum()
        union = np.logical_or(prev["mask"] > 0, st["mask"] > 0).sum() + 1e-6
        iou = inter / union
        col_sim = True
        if inter > 0:
            h1 = cv2.cvtColor(prev["img"], cv2.COLOR_BGR2HSV)[prev["mask"] > 0]
            h2 = cv2.cvtColor(st["img"], cv2.COLOR_BGR2HSV)[st["mask"] > 0]
            s1, s2 = float(h1[:, 1].mean()), float(h2[:, 1].mean())
            if s1 > 65 and s2 > 65:
                a1 = h1[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
                a2 = h2[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
                ang1 = np.arctan2(np.mean(np.sin(a1)), np.mean(np.cos(a1))) % (2.0 * np.pi)
                ang2 = np.arctan2(np.mean(np.sin(a2)), np.mean(np.cos(a2))) % (2.0 * np.pi)
                hd = abs(ang1 - ang2) * 180.0 / (2.0 * np.pi)
                hd = min(hd, 180.0 - hd)
                if hd > 18.0:
                    col_sim = False
            elif abs(s1 - s2) > 75:
                col_sim = False
        if iou > 0.78 and col_sim:
            if st["area"] >= prev["area"]:
                prev["img"] = st["img"]
                prev["mask"] = st["mask"]
                prev["area"] = st["area"]
            prev["end"] = st["end"]
            prev["dur_s"] = round((prev["end"] - prev["start"]) / fps, 3)
        else:
            merged.append(st)

    for i, st in enumerate(merged):
        st["step_id"] = i + 1
        hsv = cv2.cvtColor(st["img"], cv2.COLOR_BGR2HSV)
        pts = hsv[st["mask"] > 0]
        st["mean_sat"] = float(np.mean(pts[:, 1]))
        st["mean_val"] = float(np.mean(pts[:, 2]))
        ang = pts[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
        mean_ang = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
        if mean_ang < 0:
            mean_ang += 2.0 * np.pi
        st["mean_hue"] = float(mean_ang * 180.0 / (2.0 * np.pi))
        ys, xs = np.where(st["mask"] > 0)
        st["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return merged


def get_coarse_rect(vfull_gray, thresh=35, with_size=False):
    bw = (vfull_gray > thresh).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    ys, xs = np.where(closed > 0)
    if len(xs) < 10:
        h, w = vfull_gray.shape[:2]
        if with_size:
            return (w / 2.0, h / 2.0), 0.0, (float(w), float(h))
        return (w / 2.0, h / 2.0), 0.0
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    major, minor = max(rw, rh), min(rw, rh)
    if rw < rh:
        angle += 90.0
    if with_size:
        return (cx, cy), angle, (float(max(1.0, major)), float(max(1.0, minor)))
    return (cx, cy), angle


def _sift_similarity_init(gt_u8, gs_u8):
    """Global scale/rotation/shift initializer using SIFT + RANSAC similarity transform (handles ±180°, large shifts, 0.65x~1.5x scale)."""
    try:
        sift = cv2.SIFT_create(nfeatures=600)
        kp1, des1 = sift.detectAndCompute(gt_u8, None)
        kp2, des2 = sift.detectAndCompute(gs_u8, None)
        if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
            return None
        bf = cv2.BFMatcher(cv2.NORM_L2)
        raw_matches = bf.knnMatch(des1, des2, k=2)
        good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
        if len(good) < 6:
            return None
        pts_t = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_s = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        # ECC expects warp mapping template -> test (WARP_INVERSE_MAP maps test -> template)
        M, inliers = cv2.estimateAffinePartial2D(pts_t, pts_s, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if M is None or inliers is None or int(inliers.sum()) < 5:
            return None
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        if not (0.60 <= scale <= 1.65):
            return None
        return np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float32)
    except Exception:
        return None


def compute_robust_alignment(tmpl_vfull, test_vfull, thresh=38, use_homography=True, max_iters=140):
    """
    Scale-, rotation- (±180°), large-shift-, and glare-resistant LED alignment.
    Combines:
      1. Smart multi-cluster selection (rejects stray glare blobs larger than the panel)
      2. SIFT + RANSAC global similarity initializer
      3. Multi-orientation + scale-aware minAreaRect initializers
      4. Pyramid-accelerated Affine / Euclidean ECC + guarded Homography refinement
    Returns (best_H, best_cc, rec_ang, rec_scale, ms).
    """
    t0 = time.time()
    g_tmpl = tmpl_vfull.max(axis=2)
    g_test = test_vfull.max(axis=2)

    m_tmpl = get_largest_led_cluster_mask(g_tmpl, thresh)
    ref_area = float(m_tmpl.sum())
    gt_u8 = (g_tmpl * m_tmpl).astype(np.uint8)
    gt = cv2.GaussianBlur(gt_u8, (5, 5), 0).astype(np.float32)
    (tcx, tcy), t_ang, (t_maj, t_min) = get_coarse_rect(gt_u8, thresh, with_size=True)

    # 0.5x pyramid images for 6x faster coarse hypothesis screening + wider ECC convergence basin
    h_full, w_full = gt.shape[:2]
    pyr_s = 0.5 if w_full >= 320 else 1.0
    if pyr_s < 1.0:
        gt_pyr = cv2.GaussianBlur(cv2.resize(gt_u8, (int(w_full * pyr_s), int(h_full * pyr_s)), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        S_dn = np.array([[pyr_s, 0.0, 0.0], [0.0, pyr_s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        S_up = np.array([[1.0 / pyr_s, 0.0, 0.0], [0.0, 1.0 / pyr_s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    else:
        gt_pyr = gt
        S_dn = np.eye(3, dtype=np.float32)
        S_up = np.eye(3, dtype=np.float32)

    # Try up to top-2 candidate clusters on the test image so a giant stray glare blob never hijacks lock-on
    cand_masks = get_largest_led_cluster_mask(g_test, thresh, ref_area=ref_area, top_k=2)

    best_cc = -1.0
    best_H = np.eye(3, dtype=np.float32)
    best_gs = None
    best_prefer_aff = False
    criteria_pyr = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 70, 5e-4)
    criteria_fine = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, 1e-5)

    for m_test in cand_masks:
        gs_u8 = (g_test * m_test).astype(np.uint8)
        gs = cv2.GaussianBlur(gs_u8, (5, 5), 0).astype(np.float32)
        gs_pyr = cv2.GaussianBlur(cv2.resize(gs_u8, (gt_pyr.shape[1], gt_pyr.shape[0]), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32) if pyr_s < 1.0 else gs
        (scx, scy), s_ang, (s_maj, s_min) = get_coarse_rect(gs_u8, thresh, with_size=True)
        near_square = (min(t_min / max(1.0, t_maj), s_min / max(1.0, s_maj)) >= 0.72)

        t_diag = float(np.hypot(t_maj, t_min))
        s_diag = float(np.hypot(s_maj, s_min))
        est_scale = float(np.clip(t_diag / max(1.0, s_diag), 0.65, 1.55))

        init_candidates = []
        H_sift = _sift_similarity_init(gt_u8, gs_u8)
        if H_sift is not None:
            init_candidates.append(("sift", H_sift, True))

        flips = [0.0, 90.0, 180.0, 270.0] if near_square else [0.0, 180.0]
        scales_to_try = [est_scale] if abs(est_scale - 1.0) > 0.05 else [1.0]
        if abs(est_scale - 1.0) > 0.05:
            scales_to_try.append(1.0)

        for sc_val in scales_to_try:
            use_aff = abs(sc_val - 1.0) > 0.035
            for flip in flips:
                rot_deg = (s_ang - t_ang) + flip
                M_init = cv2.getRotationMatrix2D((scx, scy), rot_deg, sc_val)
                M_init[0, 2] += (tcx - scx)
                M_init[1, 2] += (tcy - scy)
                try:
                    H_inv = np.linalg.inv(np.vstack([M_init, [0.0, 0.0, 1.0]])).astype(np.float32)
                    init_candidates.append(("rect", H_inv, use_aff))
                except np.linalg.LinAlgError:
                    pass

        for _, H_init, prefer_affine in init_candidates:
            H_pyr_init = (S_dn @ H_init @ S_up).astype(np.float32)
            H_cand_pyr = None
            cc_pyr = -1.0
            try:
                motion = cv2.MOTION_AFFINE if prefer_affine else cv2.MOTION_EUCLIDEAN
                cc1, M1 = cv2.findTransformECC(gt_pyr, gs_pyr, H_pyr_init[:2, :].copy(), motion, criteria_pyr, None, 5)
                det1 = float(np.linalg.det(M1[:, :2]))
                if 0.40 <= abs(det1) <= 2.50:
                    H_cand_pyr = np.vstack([M1, [0.0, 0.0, 1.0]]).astype(np.float32)
                    cc_pyr = float(cc1)
            except cv2.error:
                pass

            if (H_cand_pyr is None or cc_pyr < 0.85) and not prefer_affine:
                try:
                    seed_m = H_cand_pyr[:2, :].copy() if H_cand_pyr is not None else H_pyr_init[:2, :].copy()
                    cc_a, M_a = cv2.findTransformECC(gt_pyr, gs_pyr, seed_m, cv2.MOTION_AFFINE, criteria_pyr, None, 5)
                    det_a = float(np.linalg.det(M_a[:, :2]))
                    if 0.40 <= abs(det_a) <= 2.50 and float(cc_a) > cc_pyr:
                        H_cand_pyr = np.vstack([M_a, [0.0, 0.0, 1.0]]).astype(np.float32)
                        cc_pyr = float(cc_a)
                        prefer_affine = True
                except cv2.error:
                    pass

            if H_cand_pyr is not None and cc_pyr > best_cc:
                best_cc = cc_pyr
                best_H = (S_up @ H_cand_pyr @ S_dn).astype(np.float32)
                best_gs = gs
                best_prefer_aff = prefer_affine
                if best_cc >= 0.94:
                    break

        if best_cc >= 0.94:
            break

    # Full-resolution fine ECC + guarded Homography polish on ONLY the winning candidate!
    if best_gs is not None and best_cc > 0.25:
        try:
            motion_f = cv2.MOTION_AFFINE if best_prefer_aff else cv2.MOTION_EUCLIDEAN
            cc_f, M_f = cv2.findTransformECC(gt, best_gs, best_H[:2, :].copy(), motion_f, criteria_fine, None, 5)
            det_f = float(np.linalg.det(M_f[:, :2]))
            if 0.40 <= abs(det_f) <= 2.50:
                best_H = np.vstack([M_f, [0.0, 0.0, 1.0]]).astype(np.float32)
                best_cc = float(cc_f)
        except cv2.error:
            pass
        if use_homography and best_cc > 0.30:
            try:
                cc_h, H_hom = cv2.findTransformECC(gt, best_gs, best_H.copy(), cv2.MOTION_HOMOGRAPHY, criteria_fine, None, 5)
                det_h = float(np.linalg.det(H_hom[:2, :2]))
                persp_ok = abs(float(H_hom[2, 0])) < 5e-4 and abs(float(H_hom[2, 1])) < 5e-4
                if float(cc_h) > best_cc + 0.004 and persp_ok and 0.40 <= abs(det_h) <= 2.50:
                    best_H, best_cc = H_hom, float(cc_h)
            except cv2.error:
                pass

    try:
        H_fwd = np.linalg.inv(best_H)
        rec_scale = float(np.hypot(H_fwd[0, 0], H_fwd[1, 0]))
        rec_ang = float(np.degrees(np.arctan2(-H_fwd[0, 1], H_fwd[0, 0])))
    except np.linalg.LinAlgError:
        rec_scale, rec_ang = 1.0, 0.0
    ms = round((time.time() - t0) * 1000, 1)
    return best_H, float(best_cc), rec_ang, rec_scale, ms


def align_video_to_template(tmpl_vfull, test_vfull, test_frames, thresh=38, use_homography=True):
    h, w = tmpl_vfull.shape[:2]
    best_H, best_cc, rec_ang, _rec_scale, ms = compute_robust_alignment(
        tmpl_vfull, test_vfull, thresh=thresh, use_homography=use_homography
    )
    aligned_vf = cv2.warpPerspective(test_vfull, best_H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    aligned_fr = np.empty_like(test_frames)
    for i in range(len(test_frames)):
        aligned_fr[i] = cv2.warpPerspective(
            test_frames[i], best_H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )
    return aligned_vf, aligned_fr, float(best_cc), rec_ang, ms


def warp_frames_simulate_tilt(frames, angle_deg=12.0, dx=24, dy=-16, scale=1.0):
    h, w = frames.shape[1:3]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    M[0, 2] += dx
    M[1, 2] += dy
    out = np.empty_like(frames)
    for i in range(len(frames)):
        out[i] = cv2.warpAffine(frames[i], M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return out


def learn_template_from_video(video_path, target_w=560):
    """Auto-learn a complete golden template from 1 normal board video (0 manual ROI, 0 AI training)."""
    t0 = time.time()
    raw, fps = load_video_frames(video_path, target_w=target_w)
    bg = robust_bg(raw)
    diff = compute_ambient_compensated_diff(raw, bg)
    lit_thresh = auto_lit_threshold(diff, bg)
    min_lit_px = 30 if bg.mean() > 35.0 else 12

    vfull_raw = diff.max(axis=0)
    cluster_mask = get_largest_led_cluster_mask(vfull_raw.max(axis=2), lit_thresh)
    diff_masked = diff * cluster_mask[None, :, :, None]
    vfull = diff_masked.max(axis=0)

    steps = extract_stable_steps(diff_masked, fps, lit_thresh=lit_thresh, min_lit_px=min_lit_px)
    if not steps:
        raise ValueError("未能从视频中识别到有效亮灯步骤，请确认视频中包含发光画面")

    # Render template preview image: preserve real panel shell on non-dark videos so operators immediately recognize the board!
    if bg.mean() > 25.0:
        preview = np.clip(bg.astype(np.float32) * 0.58 + vfull.astype(np.float32) * 1.35, 0, 255).astype(np.uint8)
    else:
        preview = np.clip(vfull.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(cluster_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, cnts, -1, (220, 200, 0), 1)
    for st in steps:
        if st["area"] < (vfull.shape[0] * vfull.shape[1] * 0.08):
            x1, y1, x2, y2 = st["bbox"]
            cv2.rectangle(preview, (max(0, x1 - 2), max(0, y1 - 2)), (x2 + 2, y2 + 2), (40, 235, 90), 1)
    preview = draw_cn_text(
        preview,
        f"自动示教完成: {len(steps)}步 | 阈值={lit_thresh} | FPS={fps:.0f}",
        (10, 10),
        (100, 255, 140),
        16,
        (15, 25, 15),
    )

    params = {
        "target_w": target_w,
        "fps": round(fps, 2),
        "lit_thresh": lit_thresh,
        "min_lit_px": min_lit_px,
        "is_nondark": bool(bg.mean() > 35.0),
        "edge_dilate_px": 7,
        "miss_px_thresh": 22,
        "miss_ratio_thresh": 0.22,
        "extra_px_thresh": 30,
        "hue_diff_thresh": 24.0,
        "use_homography": True,
        "step_count": len(steps),
        "learn_ms": round((time.time() - t0) * 1000, 1),
    }

    return {
        "params": params,
        "vfull": vfull,
        "cluster_mask": cluster_mask,
        "steps": steps,
        "preview_bgr": preview,
    }


def compare_single_step(tmpl_st, test_st, params):
    lit_thresh = max(25, int(params["lit_thresh"] * 0.85))
    dil = int(params.get("edge_dilate_px", 7))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil))
    k_dc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil + 4, dil + 4))

    m_tmpl = tmpl_st["mask"].astype(np.uint8)
    m_test = (test_st["img"].max(axis=2) > lit_thresh).astype(np.uint8)

    core_tmpl = cv2.erode(m_tmpl, k_erode)
    if core_tmpl.sum() < 8:
        core_tmpl = m_tmpl

    test_dil = cv2.dilate(m_test, k_dil)
    missing = np.logical_and(core_tmpl > 0, test_dil == 0).astype(np.uint8)

    dont_care = cv2.dilate(m_tmpl, k_dc)
    extra = np.logical_and(m_test > 0, dont_care == 0).astype(np.uint8)

    # Filter tiny isolated edge noise
    def clean_cc(m, min_a):
        num, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        out = np.zeros_like(m)
        for c in range(1, num):
            if stats[c, cv2.CC_STAT_AREA] >= min_a:
                out[labels == c] = 1
        return out

    missing = clean_cc(missing, 6)
    extra = clean_cc(extra, 10)

    miss_px = int(missing.sum())
    miss_ratio = miss_px / float(max(1, core_tmpl.sum()))
    extra_px = int(extra.sum())

    m1_d = cv2.dilate(m_tmpl, k_dil) > 0
    m2_d = test_dil > 0
    inter = int(np.logical_and(m1_d, m2_d).sum())
    union = int(np.logical_or(m1_d, m2_d).sum()) + 1e-6
    soft_iou = float(inter / union)

    hue_diff = 0.0
    color_ng = False
    if not params.get("disable_color_check", False):
        hue_th = float(params.get("hue_diff_thresh", 24.0))
        if tmpl_st["mean_sat"] > 65 and test_st["mean_sat"] > 65:
            d = abs(tmpl_st["mean_hue"] - test_st["mean_hue"])
            hue_diff = min(d, 180.0 - d)
            if hue_diff > hue_th:
                color_ng = True
        elif abs(tmpl_st["mean_sat"] - test_st["mean_sat"]) > 80:
            color_ng = True

    return {
        "miss_px": miss_px,
        "miss_ratio": miss_ratio,
        "extra_px": extra_px,
        "missing_mask": missing,
        "extra_mask": extra,
        "soft_iou": soft_iou,
        "hue_diff": hue_diff,
        "color_ng": color_ng,
    }


def render_ng_card(tmpl_st, test_st, step_no, status, reason, cmp_info, matched_other=None):
    """Build a crisp side-by-side comparison card (Left: Standard Template | Right: Test Board w/ Defect Box)."""
    left = np.clip(tmpl_st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
    ax1, ay1, ax2, ay2 = tmpl_st["bbox"]
    cv2.rectangle(left, (max(0, ax1 - 4), max(0, ay1 - 4)), (ax2 + 4, ay2 + 4), (255, 220, 0), 2)
    left = draw_cn_text(left, f"标准模板 Step {step_no}", (8, 8), (220, 245, 255), 15, (15, 20, 28))

    if test_st is None:
        right = np.zeros_like(left)
        cv2.rectangle(right, (max(0, ax1 - 6), max(0, ay1 - 6)), (ax2 + 6, ay2 + 6), (0, 0, 255), 3)
        right = draw_cn_text(right, f"NG: {reason}", (8, 8), (255, 90, 90), 15, (35, 10, 10))
    else:
        right = np.clip(test_st["img"].astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        if status == "OK":
            bx1, by1, bx2, by2 = test_st["bbox"]
            cv2.rectangle(right, (max(0, bx1 - 4), max(0, by1 - 4)), (bx2 + 4, by2 + 4), (40, 235, 90), 2)
            right = draw_cn_text(right, f"实测 PASS (Step {step_no})", (8, 8), (90, 255, 130), 15, (15, 30, 15))
        else:
            if matched_other is not None:
                cv2.rectangle(right, (max(0, ax1 - 5), max(0, ay1 - 5)), (ax2 + 5, ay2 + 5), (255, 220, 0), 2)
                bx1, by1, bx2, by2 = test_st["bbox"]
                cv2.rectangle(right, (max(0, bx1 - 5), max(0, by1 - 5)), (bx2 + 5, by2 + 5), (0, 0, 255), 3)
            else:
                if cmp_info and cmp_info["missing_mask"].sum() > 0:
                    num, _, stats, _ = cv2.connectedComponentsWithStats(cmp_info["missing_mask"])
                    for c in range(1, num):
                        if stats[c, cv2.CC_STAT_AREA] >= 6:
                            x, y, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
                            cv2.rectangle(right, (max(0, x - 6), max(0, y - 6)), (x + w + 6, y + h + 6), (0, 0, 255), 3)
                if cmp_info and cmp_info["extra_mask"].sum() > 0:
                    num, _, stats, _ = cv2.connectedComponentsWithStats(cmp_info["extra_mask"])
                    for c in range(1, num):
                        if stats[c, cv2.CC_STAT_AREA] >= 10:
                            x, y, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
                            cv2.rectangle(right, (max(0, x - 6), max(0, y - 6)), (x + w + 6, y + h + 6), (0, 255, 255), 3)
                if cmp_info and cmp_info["color_ng"]:
                    bx1, by1, bx2, by2 = test_st["bbox"]
                    cv2.rectangle(right, (max(0, bx1 - 6), max(0, by1 - 6)), (bx2 + 6, by2 + 6), (255, 0, 255), 3)
            right = draw_cn_text(right, f"NG: {reason}", (8, 8), (255, 95, 95), 15, (35, 10, 10))

    sep = np.full((left.shape[0], 6, 3), 50, dtype=np.uint8)
    return np.hstack([left, sep, right])


def inspect_frames_with_template(frames, fps, template_data, simulate_tilt=False, simulate_defect=None):
    """Run full fixtureless alignment + sequence inspection on frames using a loaded template."""
    t0 = time.time()
    params = template_data["params"]
    tmpl_vfull = template_data["vfull"]
    cluster_mask = template_data["cluster_mask"]
    tmpl_steps = template_data["steps"]
    lit_thresh = int(params["lit_thresh"])
    min_lit_px = int(params["min_lit_px"])

    # Resize frames to match template dimensions
    th, tw = tmpl_vfull.shape[:2]
    if frames.shape[1] != th or frames.shape[2] != tw:
        resized = np.empty((len(frames), th, tw, 3), dtype=np.uint8)
        for i in range(len(frames)):
            resized[i] = cv2.resize(frames[i], (tw, th), interpolation=cv2.INTER_AREA)
        frames = resized

    bg = robust_bg(frames)
    diff = compute_ambient_compensated_diff(frames, bg)

    # Multi-scenario stress & defect injection modes for pre-production algorithm verification
    if simulate_defect == "brightness":
        # Simulate industrial lighting dip (-15%) + mild ambient reflection outside LEDs
        diff = np.clip(diff.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    elif simulate_defect in ("dead_led", "extra_led", "color_shift", "swap_order", "dead_and_swap") and len(tmpl_steps) >= 5:
        cur_steps = extract_stable_steps(diff * cluster_mask[None, :, :, None], fps, lit_thresh=lit_thresh, min_lit_px=min_lit_px)
        # Pick clean single-icon mid steps (avoid opening/closing full-on frames)
        vfull_a = max(1, int((tmpl_vfull.max(axis=2) > lit_thresh).sum()))
        mid_idxs = [idx for idx, s in enumerate(cur_steps) if 2 <= idx <= len(cur_steps) - 2 and s["area"] < vfull_a * 0.35]
        if not mid_idxs and len(cur_steps) >= 4:
            mid_idxs = list(range(1, len(cur_steps) - 1))

        if simulate_defect == "dead_led" and mid_idxs:
            sd = cur_steps[mid_idxs[len(mid_idxs) // 2]]
            x1, y1, x2, y2 = sd["bbox"]
            diff[sd["start"]:sd["end"], max(0, y1 - 4):y2 + 5, max(0, x1 - 4):x2 + 5] = 0
        elif simulate_defect == "extra_led" and len(mid_idxs) >= 2:
            sa = cur_steps[mid_idxs[0]]
            # Find another step with non-overlapping bbox to inject as IC crosstalk
            sb = cur_steps[mid_idxs[-1]]
            for cand_i in mid_idxs[1:]:
                c_st = cur_steps[cand_i]
                if np.logical_and(sa["mask"] > 0, c_st["mask"] > 0).sum() == 0:
                    sb = c_st
                    break
            inject_img = sb["img"] * sb["mask"][:, :, None]
            for k in range(sa["start"], sa["end"]):
                diff[k] = np.maximum(diff[k], inject_img)
        elif simulate_defect == "color_shift" and mid_idxs:
            # Prefer a high-saturation step if available, otherwise mid step
            target_i = max(mid_idxs, key=lambda idx: cur_steps[idx]["mean_sat"])
            sc = cur_steps[target_i]
            m_sc = sc["mask"] > 0
            for k in range(sc["start"], sc["end"]):
                hsv = cv2.cvtColor(diff[k], cv2.COLOR_BGR2HSV)
                hsv[:, :, 0] = np.where(m_sc, (hsv[:, :, 0].astype(np.int16) + 65) % 180, hsv[:, :, 0]).astype(np.uint8)
                hsv[:, :, 1] = np.where(m_sc, np.maximum(hsv[:, :, 1], 210), hsv[:, :, 1])
                diff[k] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        elif simulate_defect == "swap_order" and len(mid_idxs) >= 2:
            ia = mid_idxs[len(mid_idxs) // 2]
            ib = ia + 1 if ia + 1 < len(cur_steps) else ia - 1
            sa, sb = cur_steps[ia], cur_steps[ib]
            la, lb = sa["end"] - sa["start"], sb["end"] - sb["start"]
            seg_a, seg_b = diff[sa["start"]:sa["end"]].copy(), diff[sb["start"]:sb["end"]].copy()
            for k in range(la):
                diff[sa["start"] + k] = seg_b[min(k, lb - 1)]
            for k in range(lb):
                diff[sb["start"] + k] = seg_a[min(k, la - 1)]
        elif simulate_defect == "dead_and_swap" and len(cur_steps) >= 8:
            sd = cur_steps[2]
            mx = (sd["bbox"][0] + sd["bbox"][2]) // 2
            diff[sd["start"]:sd["end"], :, mx:] = 0
            sa, sb = cur_steps[4], cur_steps[5]
            la, lb = sa["end"] - sa["start"], sb["end"] - sb["start"]
            seg_a, seg_b = diff[sa["start"]:sa["end"]].copy(), diff[sb["start"]:sb["end"]].copy()
            for k in range(la):
                diff[sa["start"] + k] = seg_b[min(k, lb - 1)]
            for k in range(lb):
                diff[sb["start"] + k] = seg_a[min(k, la - 1)]

    if simulate_tilt:
        diff = warp_frames_simulate_tilt(diff, angle_deg=12.5, dx=26, dy=-16)

    test_vfull = diff.max(axis=0)
    aligned_vf, aligned_frames, cc, rec_ang, align_ms = align_video_to_template(
        tmpl_vfull, test_vfull, diff, thresh=lit_thresh, use_homography=bool(params.get("use_homography", True))
    )

    aligned_masked = aligned_frames * cluster_mask[None, :, :, None]
    test_steps = extract_stable_steps(aligned_masked, fps, lit_thresh=lit_thresh, min_lit_px=min_lit_px)

    # Detect whether step counts match cleanly or if steps are missing (real dead LEDs!)
    deficits = []
    ng_cards = []
    miss_px_th = int(params.get("miss_px_thresh", 22))
    miss_ratio_th = float(params.get("miss_ratio_thresh", 0.22))
    extra_px_th = int(params.get("extra_px_thresh", 30))

    if len(test_steps) == len(tmpl_steps):
        # 1-to-1 exact sequence inspection
        for i in range(len(tmpl_steps)):
            t_st, s_st = tmpl_steps[i], test_steps[i]
            cmp = compare_single_step(t_st, s_st, params)
            is_miss = (cmp["miss_px"] >= miss_px_th and cmp["miss_ratio"] > miss_ratio_th)
            is_extra = (cmp["extra_px"] >= extra_px_th)
            status, reason, matched_other = "OK", "正常", None

            if is_miss and is_extra and cmp["soft_iou"] < 0.35:
                best_j, best_iou = -1, 0.0
                for j, cand in enumerate(tmpl_steps):
                    c2 = compare_single_step(cand, s_st, params)
                    if c2["soft_iou"] > best_iou and not c2["color_ng"]:
                        best_iou, best_j = c2["soft_iou"], j
                if best_j != -1 and best_j != i and best_iou > 0.50:
                    status, matched_other = "NG", best_j + 1
                    reason = f"灯序错乱! 应亮Step{i+1}, 实亮Step{best_j+1}"

            if status == "OK":
                issues = []
                if is_miss:
                    issues.append(f"不亮/缺段(缺{cmp['miss_px']}px)")
                if is_extra:
                    issues.append(f"串亮/漏光(多{cmp['extra_px']}px)")
                if cmp["color_ng"]:
                    issues.append(f"颜色错误(色相偏{cmp['hue_diff']:.0f}°)")
                if issues:
                    status, reason = "NG", " + ".join(issues)

            if status == "NG":
                deficits.append({"step": i + 1, "reason": reason})
                if len(ng_cards) < 6:
                    ng_cards.append({
                        "step": i + 1,
                        "reason": reason,
                        "img_bgr": render_ng_card(t_st, s_st, i + 1, "NG", reason, cmp, matched_other),
                    })
    else:
        # Monotonic RGB-aware alignment (handles real missing dead steps like Board C!)
        c_ptr = 0
        for i, t_st in enumerate(tmpl_steps):
            # Ignore optional trailing extra full-on step if test ended right after main cycle
            if i == len(tmpl_steps) - 1 and c_ptr >= len(test_steps) and t_st["area"] > tmpl_vfull.shape[0] * tmpl_vfull.shape[1] * 0.05:
                continue
            best_j, best_iou = -1, 0.0
            for j in range(c_ptr, min(len(test_steps), c_ptr + 4)):
                cmp_cand = compare_single_step(t_st, test_steps[j], params)
                if cmp_cand["soft_iou"] > best_iou and not cmp_cand["color_ng"]:
                    best_iou, best_j = cmp_cand["soft_iou"], j
            if best_j != -1 and best_iou >= 0.35:
                s_st = test_steps[best_j]
                c_ptr = best_j + 1
                cmp = compare_single_step(t_st, s_st, params)
                # Check genuine missing chunk on multi-icon frames (like full-on / checkerboard)
                is_miss = (cmp["miss_px"] >= max(35, miss_px_th) and (cmp["miss_ratio"] > miss_ratio_th or i < 3))
                if is_miss:
                    reason = f"缺灯/不亮(缺{cmp['miss_px']}px)"
                    deficits.append({"step": i + 1, "reason": reason})
                    if len(ng_cards) < 6:
                        ng_cards.append({
                            "step": i + 1,
                            "reason": reason,
                            "img_bgr": render_ng_card(t_st, s_st, i + 1, "NG", reason, cmp),
                        })
            else:
                reason = f"死灯/漏步! Step{i+1}全程未亮"
                deficits.append({"step": i + 1, "reason": reason})
                if len(ng_cards) < 6:
                    ng_cards.append({
                        "step": i + 1,
                        "reason": reason,
                        "img_bgr": render_ng_card(t_st, None, i + 1, "NG", reason, None),
                    })

    total_ms = round((time.time() - t0) * 1000, 1)
    if cc < 0.35:
        deficits.insert(0, {"step": 0, "reason": f"板件定位相关性过低 (ECC={cc:.2f})，请检查是否出画、缩放过大或放错料号"})
    overall = "PASS" if len(deficits) == 0 else "NG"

    # Build overview image (either first NG card or PASS aligned virtual full-on)
    if ng_cards:
        overview_bgr = ng_cards[0]["img_bgr"]
    else:
        overview_bgr = np.clip(aligned_vf.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        overview_bgr = draw_cn_text(
            overview_bgr,
            f"全部 {len(tmpl_steps)} 步检测 PASS | 摆正={rec_ang:+.2f}° | {total_ms:.0f}ms",
            (10, 10),
            (80, 255, 120),
            16,
            (15, 30, 15),
        )

    return {
        "overall": overall,
        "ng_count": len(deficits),
        "checked_steps": len(tmpl_steps),
        "test_steps_found": len(test_steps),
        "ecc": round(cc, 4),
        "angle_deg": round(rec_ang, 2),
        "align_ms": align_ms,
        "total_ms": total_ms,
        "defects": deficits,
        "ng_cards": ng_cards,
        "overview_bgr": overview_bgr,
    }
