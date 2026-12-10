import time
import cv2
import numpy as np
from core import vision_engine as ve


def align_single_image(tmpl_vfull, test_img, thresh=38, use_homography=True):
    """Fast scale-, rotation-, shift-, and glare-resistant alignment of a single frame to template."""
    best_H, best_cc, rec_ang, _rec_scale, ms = ve.compute_robust_alignment(
        tmpl_vfull, test_img, thresh=thresh, use_homography=use_homography, max_iters=110
    )
    return best_H, float(best_cc), rec_ang, ms


class RealtimeInspectionSession:
    """
    True frame-by-frame live streaming inspection engine.
    Supports BOTH:
      - Mode A (opening full-on frame): locks alignment on frame 1 and evaluates EVERY step live (<10ms/frame)!
      - Mode B (no opening full-on, e.g. GREE non-dark): live-tracks every lit icon while streaming,
        then runs 0.3s virtual-full-on alignment + full verification upon cycle end!
    """

    def __init__(self, pack_data: dict, fps: float = 30.0, initial_bg: np.ndarray = None):
        self.pack = pack_data
        self.params = pack_data["params"]
        self.tmpl_vfull = pack_data["vfull"]
        self.cluster_mask = pack_data["cluster_mask"]
        self.tmpl_steps = pack_data["steps"]
        self.th, self.tw = self.tmpl_vfull.shape[:2]

        self.fps = float(fps)
        self.lit_thresh = int(self.params["lit_thresh"])
        self.min_lit_px = int(self.params["min_lit_px"])
        self.is_nondark = bool(self.params.get("is_nondark", False))

        # Does template start with a full-on frame? Compare Step 0 area against total virtual-full-on lit area!
        vfull_lit_area = max(1, int((self.tmpl_vfull.max(axis=2) > self.lit_thresh).sum()))
        self.has_initial_full_on = (
            len(self.tmpl_steps) > 0 and (self.tmpl_steps[0]["area"] / float(vfull_lit_area)) >= 0.45
        )

        self.bg_frame = None
        if initial_bg is not None:
            self.bg_frame = cv2.resize(initial_bg, (self.tw, self.th), interpolation=cv2.INTER_AREA)

        self.state = "WAITING"  # WAITING -> RUNNING -> FINISHED
        self.aligned_H = None
        self.ecc = 0.0
        self.angle_deg = 0.0
        self.align_ms = 0.0

        self.frame_idx = 0
        self.dark_streak = 0
        self.start_ts = time.time()

        # Live step tracking
        self.tmpl_ptr = 0
        self.prev_mask = None
        self.prev_diff = None
        self.cur_seg_frames = []
        self.cur_seg_judged = False
        self.last_step_overlay = None  # {"status", "reason", "tmpl", "test", "cmp", "matched_other", "step_no"}
        self._lock_buf = []  # Stabilized warmup frames for Mode A opening full-on lock-on

        # Collected results
        self.defects = []
        self.ng_cards = []
        self.checked_steps_live = 0
        self.captured_steps_mode_b = 0

        # Buffer for Mode B (when no opening full-on exists)
        self.recorded_diffs = []
        self.running_vfull = np.zeros((self.th, self.tw, 3), dtype=np.uint8)
        self.cnts_cluster, _ = cv2.findContours(self.cluster_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def _compute_diff(self, frame_rs):
        if self.bg_frame is None:
            # If frame 0 in a darkbox video is already lit (e.g. Board B), use pure black as bg
            if not self.is_nondark and frame_rs.mean() < 25.0:
                self.bg_frame = np.zeros_like(frame_rs)
            else:
                self.bg_frame = frame_rs.copy()
        elif self.is_nondark or float(self.bg_frame.mean()) > 25.0:
            # Self-healing non-dark background:
            # 1) If an LED happened to be ON in Frame 0, pulling down to darker pixels heals it the moment it turns OFF!
            # 2) Scalar ambient shift compensation cancels uniform overhead factory lighting drift.
            bg_m = float(self.bg_frame.mean())
            fr_m = float(frame_rs.mean())
            if abs(fr_m - bg_m) < 18.0:
                self.bg_frame = np.minimum(self.bg_frame, frame_rs)

        delta = frame_rs.astype(np.int16) - self.bg_frame.astype(np.int16)
        if self.is_nondark or float(self.bg_frame.mean()) > 25.0:
            sub = delta[::8, ::8, :]
            shift = int(np.clip(np.median(sub), -30, 30))
            if abs(shift) >= 2:
                delta = delta - shift
        diff = np.clip(delta, 0, 255).astype(np.uint8)
        # In WAITING state before LEDs turn on, track slow ambient baseline smoothly
        if self.state == "WAITING" and (self.is_nondark or float(self.bg_frame.mean()) > 25.0):
            if int((diff.max(axis=2) > self.lit_thresh).sum()) < self.min_lit_px:
                self.bg_frame = np.clip(
                    self.bg_frame.astype(np.float32) * 0.90 + frame_rs.astype(np.float32) * 0.10,
                    0, 255,
                ).astype(np.uint8)
        return diff

    def _try_micro_drift_compensate(self, tmpl_st, test_st, cmp):
        """
        Sub-millisecond mid-run vibration/micro-drift compensation (<= 14px).
        Strictly requires matched lit area (±25%) and zero residual miss/extra after shift so a real
        dead LED, IC crosstalk, or swapped step can NEVER be masked!
        """
        if self.aligned_H is None:
            return None
        if cmp["miss_px"] <= 0 and cmp["extra_px"] <= 0:
            return None
        t_area = max(1, int(tmpl_st["area"]))
        s_area = max(1, int(test_st["area"]))
        if abs(s_area - t_area) / float(t_area) > 0.22:
            return None
        try:
            f_tmpl = cv2.GaussianBlur(tmpl_st["mask"].astype(np.float32), (5, 5), 0)
            f_test = cv2.GaussianBlur(test_st["mask"].astype(np.float32), (5, 5), 0)
            (dx, dy), resp = cv2.phaseCorrelate(f_test, f_tmpl)
            dist = float(np.hypot(dx, dy))
            if not (2.0 <= dist <= 14.0) or resp < 0.20:
                return None
            M_shift = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            shifted_img = cv2.warpAffine(test_st["img"], M_shift, (self.tw, self.th), flags=cv2.INTER_LINEAR)
            shifted_st = self._make_step_obj([shifted_img, shifted_img])
            if shifted_st is None:
                return None
            cmp_after = ve.compare_single_step(tmpl_st, shifted_st, self.params)
            if cmp_after["miss_px"] == 0 and cmp_after["extra_px"] == 0 and cmp_after["soft_iou"] >= 0.72:
                # Compose shift into aligned_H (recall WARP_INVERSE_MAP maps aligned -> raw via aligned_H)
                T_inv = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]], dtype=np.float32)
                self.aligned_H = (self.aligned_H @ T_inv).astype(np.float32)
                return shifted_st, cmp_after
        except Exception:
            pass
        return None

    def _make_step_obj(self, seg_frames):
        trim = 1 if len(seg_frames) >= 4 else 0
        med = np.median(seg_frames[trim : len(seg_frames) - trim], axis=0).astype(np.uint8)
        m = (med.max(axis=2) > self.lit_thresh).astype(np.uint8)
        area = int(m.sum())
        if area < self.min_lit_px:
            return None
        hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
        pts = hsv[m > 0]
        ang = pts[:, 0].astype(np.float32) * (2.0 * np.pi / 180.0)
        mean_ang = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
        if mean_ang < 0:
            mean_ang += 2.0 * np.pi
        ys, xs = np.where(m > 0)
        return {
            "img": med,
            "mask": m,
            "area": area,
            "mean_sat": float(np.mean(pts[:, 1])),
            "mean_val": float(np.mean(pts[:, 2])),
            "mean_hue": float(mean_ang * 180.0 / (2.0 * np.pi)),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        }

    def _judge_current_segment_live(self):
        if self.cur_seg_judged or len(self.cur_seg_frames) < 2:
            return None
        st = self._make_step_obj(self.cur_seg_frames)
        if st is None:
            return None
        self.cur_seg_judged = True

        if self.tmpl_ptr >= len(self.tmpl_steps):
            return None

        # Deduplicate brief PWM/shutter flicker continuation of the step we JUST judged
        if self.tmpl_ptr > 0:
            prev_cmp = ve.compare_single_step(self.tmpl_steps[self.tmpl_ptr - 1], st, self.params)
            cur_cmp = ve.compare_single_step(self.tmpl_steps[self.tmpl_ptr], st, self.params)
            prev_match = (prev_cmp["soft_iou"] >= 0.72 and not prev_cmp["color_ng"] and prev_cmp["hue_diff"] <= 14.0)
            cur_match = (cur_cmp["soft_iou"] >= 0.45 and not cur_cmp["color_ng"] and cur_cmp["hue_diff"] < prev_cmp["hue_diff"])
            if prev_match and not cur_match:
                return None

        # Match against tmpl_steps[ptr : ptr+4] with sequential & hue preference
        # (prevents same-position RGB color steps from skipping the current step!)
        best_j, best_iou, best_rank = -1, 0.0, -1e9
        for j in range(self.tmpl_ptr, min(len(self.tmpl_steps), self.tmpl_ptr + 4)):
            cmp_c = ve.compare_single_step(self.tmpl_steps[j], st, self.params)
            score = cmp_c["soft_iou"]
            if cmp_c["miss_px"] == 0 and cmp_c["extra_px"] == 0 and score >= 0.12:
                score = max(score, 0.55)
            if not cmp_c["color_ng"] and score >= 0.35:
                rank = score - 0.08 * (j - self.tmpl_ptr) - 0.004 * float(cmp_c["hue_diff"])
                if rank > best_rank:
                    best_rank, best_iou, best_j = rank, score, j

        new_events = []
        miss_px_th = int(self.params.get("miss_px_thresh", 22))
        miss_ratio_th = float(self.params.get("miss_ratio_thresh", 0.22))
        extra_px_th = int(self.params.get("extra_px_thresh", 30))

        if best_j != -1 and best_iou >= 0.35:
            # Any skipped steps between tmpl_ptr and best_j are REAL DEAD / MISSING STEPS!
            for skipped in range(self.tmpl_ptr, best_j):
                t_skip = self.tmpl_steps[skipped]
                reason = f"死灯/漏步! Step{skipped + 1}全程未亮"
                self.defects.append({"step": skipped + 1, "reason": reason})
                if len(self.ng_cards) < 8:
                    self.ng_cards.append({
                        "step": skipped + 1,
                        "reason": reason,
                        "img_bgr": ve.render_ng_card(t_skip, None, skipped + 1, "NG", reason, None),
                    })
                new_events.append({"step": skipped + 1, "status": "NG", "reason": reason})

            t_st = self.tmpl_steps[best_j]
            cmp = ve.compare_single_step(t_st, st, self.params)
            is_miss = (cmp["miss_px"] >= max(30, miss_px_th) and (cmp["miss_ratio"] > miss_ratio_th or best_j < 3))
            is_extra = (cmp["extra_px"] >= extra_px_th and best_j >= 3)
            if is_miss or is_extra:
                fixed = self._try_micro_drift_compensate(t_st, st, cmp)
                if fixed is not None:
                    st, cmp = fixed
                    is_miss, is_extra = False, False
            issues = []
            if is_miss:
                issues.append(f"缺灯/不亮(缺{cmp['miss_px']}px)")
            if is_extra:
                issues.append(f"串亮/漏光(多{cmp['extra_px']}px)")
            if cmp["color_ng"]:
                issues.append(f"颜色错误(色相偏{cmp['hue_diff']:.0f}°)")

            status = "NG" if issues else "OK"
            reason = " + ".join(issues) if issues else "PASS"
            step_no = best_j + 1
            if status == "NG":
                self.defects.append({"step": step_no, "reason": reason})
                if len(self.ng_cards) < 8:
                    self.ng_cards.append({
                        "step": step_no,
                        "reason": reason,
                        "img_bgr": ve.render_ng_card(t_st, st, step_no, "NG", reason, cmp),
                    })
            self.last_step_overlay = {
                "step_no": step_no, "status": status, "reason": reason,
                "tmpl": t_st, "test": st, "cmp": cmp, "matched_other": None,
            }
            new_events.append({"step": step_no, "status": status, "reason": reason})
            self.tmpl_ptr = best_j + 1
            self.checked_steps_live = self.tmpl_ptr
        else:
            # Check if it's a passable thin segment, color error, or sequence swap!
            t_st = self.tmpl_steps[self.tmpl_ptr]
            cmp = ve.compare_single_step(t_st, st, self.params)
            step_no = self.tmpl_ptr + 1
            matched_other = None
            fixed = self._try_micro_drift_compensate(t_st, st, cmp)
            if fixed is not None:
                st, cmp = fixed
            if cmp["miss_px"] == 0 and cmp["extra_px"] == 0 and not cmp["color_ng"] and cmp["soft_iou"] >= 0.10:
                self.last_step_overlay = {
                    "step_no": step_no, "status": "OK", "reason": "PASS",
                    "tmpl": t_st, "test": st, "cmp": cmp, "matched_other": None,
                }
                new_events.append({"step": step_no, "status": "OK", "reason": "PASS"})
                self.tmpl_ptr += 1
                self.checked_steps_live = self.tmpl_ptr
                return new_events

            if cmp["color_ng"] and (cmp["soft_iou"] >= 0.25 or (cmp["miss_px"] == 0 and cmp["extra_px"] == 0)):
                reason = f"颜色错误(色相偏{cmp['hue_diff']:.0f}°)"
            else:
                # Search full template for swapped step
                o_j, o_iou = -1, 0.0
                for j, cand in enumerate(self.tmpl_steps):
                    c2 = ve.compare_single_step(cand, st, self.params)
                    if c2["soft_iou"] > o_iou and not c2["color_ng"]:
                        o_iou, o_j = c2["soft_iou"], j
                if o_j != -1 and o_j != self.tmpl_ptr and o_iou >= 0.45:
                    matched_other = o_j + 1
                    reason = f"灯序错乱! 应亮Step{step_no}, 实亮Step{matched_other}"
                else:
                    reason = f"图形/亮区异常(缺{cmp['miss_px']}px, 多{cmp['extra_px']}px)"

            self.defects.append({"step": step_no, "reason": reason})
            if len(self.ng_cards) < 8:
                self.ng_cards.append({
                    "step": step_no,
                    "reason": reason,
                    "img_bgr": ve.render_ng_card(t_st, st, step_no, "NG", reason, cmp, matched_other),
                })
            self.last_step_overlay = {
                "step_no": step_no, "status": "NG", "reason": reason,
                "tmpl": t_st, "test": st, "cmp": cmp, "matched_other": matched_other,
            }
            new_events.append({"step": step_no, "status": "NG", "reason": reason})
            self.tmpl_ptr += 1
            self.checked_steps_live = self.tmpl_ptr

        return new_events

    def _draw_live_frame(self, base_bgr, mask_cur, status_banner):
        vis = base_bgr.copy()
        if not self.is_nondark:
            vis = np.clip(vis.astype(np.float32) * 1.35, 0, 255).astype(np.uint8)
        if self.aligned_H is not None:
            cv2.drawContours(vis, self.cnts_cluster, -1, (160, 140, 0), 1)

        ov = self.last_step_overlay
        if ov is not None and self.aligned_H is not None:
            if ov["status"] == "OK":
                x1, y1, x2, y2 = ov["test"]["bbox"]
                cv2.rectangle(vis, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), (40, 235, 90), 2)
            else:
                if ov["matched_other"] is not None:
                    ex1, ey1, ex2, ey2 = ov["tmpl"]["bbox"]
                    ax1, ay1, ax2, ay2 = ov["test"]["bbox"]
                    cv2.rectangle(vis, (max(0, ex1 - 5), max(0, ey1 - 5)), (ex2 + 5, ey2 + 5), (255, 220, 0), 2)
                    cv2.rectangle(vis, (max(0, ax1 - 5), max(0, ay1 - 5)), (ax2 + 5, ay2 + 5), (0, 0, 255), 3)
                else:
                    cmp = ov["cmp"]
                    if cmp and cmp["missing_mask"].sum() > 0:
                        num, _, stats, _ = cv2.connectedComponentsWithStats(cmp["missing_mask"])
                        for c in range(1, num):
                            if stats[c, cv2.CC_STAT_AREA] >= 6:
                                x, y, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
                                cv2.rectangle(vis, (max(0, x - 6), max(0, y - 6)), (x + w + 6, y + h + 6), (0, 0, 255), 3)
                    if cmp and cmp["extra_mask"].sum() > 0:
                        num, _, stats, _ = cv2.connectedComponentsWithStats(cmp["extra_mask"])
                        for c in range(1, num):
                            if stats[c, cv2.CC_STAT_AREA] >= 10:
                                x, y, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
                                cv2.rectangle(vis, (max(0, x - 6), max(0, y - 6)), (x + w + 6, y + h + 6), (0, 255, 255), 3)
                    if cmp and cmp["color_ng"]:
                        ax1, ay1, ax2, ay2 = ov["test"]["bbox"]
                        cv2.rectangle(vis, (max(0, ax1 - 6), max(0, ay1 - 6)), (ax2 + 6, ay2 + 6), (255, 0, 255), 3)
        elif mask_cur is not None and mask_cur.sum() >= self.min_lit_px:
            # Mode B live tracking box while collecting
            ys, xs = np.where(mask_cur > 0)
            cv2.rectangle(vis, (max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4)), (int(xs.max()) + 4, int(ys.max()) + 4), (255, 210, 0), 2)

        col = (90, 255, 130) if "PASS" in status_banner or "锁定" in status_banner else (
            (255, 95, 95) if "NG" in status_banner else (220, 235, 255)
        )
        vis = ve.draw_cn_text(vis, status_banner, (10, 10), col, 15, (15, 20, 28))
        return vis

    def process_frame(self, raw_bgr):
        """Process 1 live frame and return annotated BGR + live telemetry."""
        self.frame_idx += 1
        rs = cv2.resize(raw_bgr, (self.tw, self.th), interpolation=cv2.INTER_AREA)
        diff = self._compute_diff(rs)
        lit_mask = (diff.max(axis=2) > self.lit_thresh)
        lit_px = int(lit_mask.sum())

        events = []
        status_banner = "等待通电亮灯..."

        if self.state == "WAITING":
            if lit_px >= self.min_lit_px:
                self.state = "RUNNING"
                self.dark_streak = 0
            else:
                vis = self._draw_live_frame(rs, None, "待机监测中：等待板子通电亮灯...")
                return {
                    "vis_bgr": vis, "state": self.state, "step": 0, "total_steps": len(self.tmpl_steps),
                    "ng_count": 0, "aligned": False, "angle_deg": 0.0, "ecc": 0.0,
                    "events": [], "auto_done": False,
                }

        # State == RUNNING
        self.running_vfull = np.maximum(self.running_vfull, diff)

        # Mode A (has opening full-on): buffer ~5-6 opening frames to skip initial turn-on bloom/motion,
        # then align on the stabilized median frame against template Step 0 (or vfull)!
        if self.aligned_H is None and self.has_initial_full_on:
            min_lock_area = int(self.tmpl_steps[0]["area"] * 0.52)
            warmup_need = 6 if self.fps >= 45.0 else 4
            if lit_px >= min_lock_area:
                self._lock_buf.append(diff.copy())
            if len(self._lock_buf) >= warmup_need or (len(self._lock_buf) >= 2 and lit_px < min_lock_area):
                tail = self._lock_buf[max(0, len(self._lock_buf) - 3):]
                stable_img = np.median(tail, axis=0).astype(np.uint8)
                ref_img = self.tmpl_steps[0]["img"] if len(self.tmpl_steps) > 0 else self.tmpl_vfull
                use_h = bool(self.params.get("use_homography", True))
                H1, cc1, ang1, ms1 = align_single_image(ref_img, stable_img, thresh=self.lit_thresh, use_homography=use_h)
                if cc1 < 0.90:
                    H2, cc2, ang2, ms2 = align_single_image(self.tmpl_vfull, stable_img, thresh=self.lit_thresh, use_homography=use_h)
                    if cc2 > cc1:
                        H1, cc1, ang1, ms1 = H2, cc2, ang2, ms1 + ms2
                self.aligned_H, self.ecc, self.angle_deg, self.align_ms = H1, cc1, ang1, ms1
                status_banner = f"已自动锁位 ({self.angle_deg:+.2f}°, ECC={self.ecc:.3f})"
                self._lock_buf = []
                self.prev_mask = None
                self.prev_diff = None
                self.cur_seg_frames = []
                self.cur_seg_judged = False

        if self.aligned_H is not None:
            # LIVE MODE A: Warp frame in 1ms and evaluate step transitions IN REAL TIME!
            al_raw = cv2.warpPerspective(rs, self.aligned_H, (self.tw, self.th), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            al_diff = cv2.warpPerspective(diff, self.aligned_H, (self.tw, self.th), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            al_masked = al_diff * self.cluster_mask[:, :, None]
            cur_m = (al_masked.max(axis=2) > self.lit_thresh)
            cur_a = int(cur_m.sum())

            if cur_a < self.min_lit_px:
                self.dark_streak += 1
                if len(self.cur_seg_frames) >= 2 and not self.cur_seg_judged:
                    ev = self._judge_current_segment_live()
                    if ev:
                        events.extend(ev)
                self.cur_seg_frames = []
                self.cur_seg_judged = False
                self.prev_mask = None
                self.last_step_overlay = None
                status_banner = f"实时检测中: Step {self.tmpl_ptr}/{len(self.tmpl_steps)} (切换间隔)"
            else:
                self.dark_streak = 0
                is_same = False
                if self.prev_mask is not None and self.prev_diff is not None:
                    inter = int(np.logical_and(self.prev_mask, cur_m).sum())
                    union = int(np.logical_or(self.prev_mask, cur_m).sum()) + 1e-6
                    if (inter / union) >= 0.72:
                        c0 = self.prev_diff[self.prev_mask & cur_m].mean(axis=0)
                        c1 = al_masked[self.prev_mask & cur_m].mean(axis=0)
                        n0 = c0 / (np.linalg.norm(c0) + 1e-6)
                        n1 = c1 / (np.linalg.norm(c1) + 1e-6)
                        if np.linalg.norm(n0 - n1) <= 0.28:
                            is_same = True

                if is_same:
                    self.cur_seg_frames.append(al_masked)
                    # Judge live as soon as 3 stable frames arrive (within ~50ms of the icon lighting up!)
                    if len(self.cur_seg_frames) == 3 and not self.cur_seg_judged:
                        ev = self._judge_current_segment_live()
                        if ev:
                            events.extend(ev)
                else:
                    # Transition! Judge previous short segment if needed, start new segment
                    if len(self.cur_seg_frames) >= 2 and not self.cur_seg_judged:
                        ev = self._judge_current_segment_live()
                        if ev:
                            events.extend(ev)
                    self.cur_seg_frames = [al_masked]
                    self.cur_seg_judged = False
                    self.last_step_overlay = None

                self.prev_mask = cur_m
                self.prev_diff = al_masked

                if self.last_step_overlay:
                    ov = self.last_step_overlay
                    status_banner = f"Step {ov['step_no']}/{len(self.tmpl_steps)} | {ov['status']}: {ov['reason']}"
                else:
                    status_banner = f"实时检测中: Step {self.tmpl_ptr + 1}/{len(self.tmpl_steps)}..."

            vis = self._draw_live_frame(al_raw if self.is_nondark else al_diff, cur_m, status_banner)
        else:
            # LIVE MODE B (no opening full-on frame, e.g. GREE non-dark):
            # Record diffs while live-tracking lit icons; auto-align & verify in 0.3s at end!
            self.recorded_diffs.append(diff)
            if lit_px < self.min_lit_px:
                self.dark_streak += 1
            else:
                self.dark_streak = 0
                if self.prev_mask is None or (np.logical_and(self.prev_mask, lit_mask).sum() / (np.logical_or(self.prev_mask, lit_mask).sum() + 1e-6)) < 0.70:
                    self.captured_steps_mode_b += 1
                self.prev_mask = lit_mask
            status_banner = f"实时追踪采集(无开头全亮): 已捕获 {self.captured_steps_mode_b} 步 (结束0.3秒自动摆正全检)"
            vis = self._draw_live_frame(rs, lit_mask, status_banner)

        auto_done = (self.dark_streak >= int(self.fps * 2.2) and (self.tmpl_ptr >= 3 or self.captured_steps_mode_b >= 3))
        return {
            "vis_bgr": vis,
            "state": self.state,
            "step": self.tmpl_ptr if self.aligned_H is not None else self.captured_steps_mode_b,
            "total_steps": len(self.tmpl_steps),
            "ng_count": len(self.defects),
            "aligned": self.aligned_H is not None,
            "angle_deg": round(self.angle_deg, 2),
            "ecc": round(self.ecc, 4),
            "events": events,
            "auto_done": auto_done,
        }

    def _filter_defects(self, defects):
        post_filter = self.pack.get("plugin_ns", {}).get("post_filter_defects")
        if post_filter is not None:
            try:
                return list(post_filter([d.copy() for d in defects], {"manifest": self.pack["manifest"]}))
            except Exception:
                pass
        return defects.copy()

    def finalize(self):
        """Finalize live step coverage or fall back to virtual-full-on batch inspection."""
        self.state = "FINISHED"
        if self.aligned_H is None:
            res = self._finalize_batch()
            defects = self._filter_defects(res["defects"])
            res.update(defects=defects, ng_count=len(defects), overall="NG" if defects else "PASS")
            return res

        self._judge_current_segment_live()
        total_ms = round((time.time() - self.start_ts) * 1000, 1)
        total_steps = len(self.tmpl_steps)
        defects = self._filter_defects(self.defects)
        reported = {(d["step"], d["reason"]) for d in defects}
        ng_cards = [c for c in self.ng_cards if (c["step"], c["reason"]) in reported]

        # Coverage is independent of the pack's defect filter. The live pointer already
        # accounts for any skipped steps reported by the matcher between observed steps.
        first_uncovered = self.tmpl_ptr + 1
        reason = "步骤未覆盖（检测结束前缺少有效画面）"
        for step_no in range(first_uncovered, total_steps + 1):
            defects.append({"step": step_no, "reason": reason})
            if len(ng_cards) < 8:
                ng_cards.append({
                    "step": step_no,
                    "reason": reason,
                    "img_bgr": ve.render_ng_card(self.tmpl_steps[step_no - 1], None, step_no, "NG", reason, None),
                })

        overall = "NG" if defects else "PASS"
        if first_uncovered <= total_steps:
            steps = str(total_steps) if first_uncovered == total_steps else f"{first_uncovered}-{total_steps}"
            ov_bgr = self._draw_final_banner(f"NG | Step {steps} 未覆盖（缺少有效画面）", overall)
        elif ng_cards:
            ov_bgr = ng_cards[0]["img_bgr"]
        else:
            banner = f"实时检测 NG ({len(defects)}项)" if defects else f"实时检测全部 PASS ({total_steps}步)"
            ov_bgr = self._draw_final_banner(banner, overall)
        return {
            "overall": overall,
            "ng_count": len(defects),
            "checked_steps": total_steps,
            "test_steps_found": self.tmpl_ptr,
            "ecc": round(self.ecc, 4),
            "angle_deg": round(self.angle_deg, 2),
            "align_ms": self.align_ms,
            "total_ms": total_ms,
            "defects": defects,
            "ng_cards": ng_cards,
            "overview_bgr": ov_bgr,
        }

    def _draw_final_banner(self, banner, overall):
        aligned_vfull = cv2.warpPerspective(
            self.running_vfull, self.aligned_H, (self.tw, self.th), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )
        color, background = ((80, 255, 120), (15, 30, 15)) if overall == "PASS" else ((255, 95, 95), (35, 10, 10))
        return ve.draw_cn_text(aligned_vfull, banner, (10, 10), color, 16, background)

    def _finalize_batch(self):
        # Mode B finalize: run full batch Virtual Full-On alignment on collected diffs (takes ~0.3s!)
        if len(self.recorded_diffs) < 5:
            return {
                "overall": "NG", "ng_count": 1, "checked_steps": len(self.tmpl_steps), "test_steps_found": 0,
                "ecc": 0.0, "angle_deg": 0.0, "align_ms": 0.0, "total_ms": 0.0,
                "defects": [{"step": 1, "reason": "未检测到有效亮灯画面"}], "ng_cards": [],
                "overview_bgr": np.zeros((self.th, self.tw, 3), dtype=np.uint8),
            }
        arr = np.array(self.recorded_diffs, dtype=np.uint8)
        # Note: arr is already background-subtracted; pass directly with black bg!
        # Slightly wrap so inspect_frames_with_template sees clean diff frames:
        return ve.inspect_frames_with_template(arr, self.fps, self.pack, simulate_tilt=False, simulate_defect=None)
