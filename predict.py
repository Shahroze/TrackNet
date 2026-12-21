from argparse import ArgumentParser
from TrackNet import TrackNet
import torchvision
import torch
import cv2 as cv
import numpy as np
from pathlib import Path
import csv
import smart_track as st      # whole-clip path finding (smart_track.py, same folder)


def is_circular(original_frame, cx, cy, radius=12):
    """Checks whether the region around a candidate position is actually round,
    like a ball — used to reject shoe/toe/pad false positives that happen to
    sit in a spatially plausible location near the batsman."""
    x1, y1 = max(0, int(cx - radius)), max(0, int(cy - radius))
    x2, y2 = min(original_frame.shape[1], int(cx + radius)), min(original_frame.shape[0], int(cy + radius))
    patch = original_frame[y1:y2, x1:x2]
    if patch.size == 0:
        return 0
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    c = max(contours, key=cv.contourArea)
    area = cv.contourArea(c)
    perimeter = cv.arcLength(c, True)
    return 4 * np.pi * area / (perimeter ** 2) if perimeter else 0


def get_ball_position(img, original_frame, opt, thr=None):
    thr = opt.brightness_thresh if thr is None else thr
    ret, thresh = cv.threshold(img, thr, 1, 0)
    thresh = cv.convertScaleAbs(thresh)
    contours, hierarchy = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

    if len(contours) != 0:
        c = max(contours, key=cv.contourArea)
        x, y, w, h = cv.boundingRect(c)
        roi = img[y:y+h, x:x+w]
        if roi.size > 0:
            peak_idx = np.unravel_index(np.argmax(roi), roi.shape)
            cy, cx = y + peak_idx[0], x + peak_idx[1]
        else:
            cx, cy = x + w // 2, y + h // 2

        # reject candidates that aren't actually round — catches shoe/toe/pad
        # false positives sitting near the ball's real path
        circ = is_circular(original_frame, cx, cy)
        if circ < opt.min_circularity:
            return None

        return cx, cy
    return None


class TrajectorySmoother:
    """Published TrackNet-style trajectory cleanup: rejects raw detections that
    either jump too far frame-to-frame, or don't fit the ball's actual ballistic
    curve over a sliding window — catching false detections (e.g. a bowler's arm)
    that move smoothly on their own but don't match the ball's real arc."""
    def __init__(self, jump_thresh=100, window_size=7, curve_thresh=50):
        self.jump_thresh = jump_thresh
        self.window_size = window_size
        self.curve_thresh = curve_thresh
        self.accepted = []

    def update(self, raw_pos, frame_idx):
        if raw_pos is None:
            return None

        cx, cy = raw_pos

        if self.accepted:
            _, lx, ly = self.accepted[-1]
            if np.hypot(cx - lx, cy - ly) > self.jump_thresh:
                return None

        self.accepted.append((frame_idx, cx, cy))
        self.accepted = self.accepted[-50:]

        window = self.accepted[-self.window_size:]
        if len(window) > 3:
            ts = np.array([p[0] for p in window], dtype=np.float32)
            xs = np.array([p[1] for p in window], dtype=np.float32)
            ys = np.array([p[2] for p in window], dtype=np.float32)
            x_coeffs = np.polyfit(ts, xs, 2)
            y_coeffs = np.polyfit(ts, ys, 2)
            fit_x = np.polyval(x_coeffs, frame_idx)
            fit_y = np.polyval(y_coeffs, frame_idx)
            if np.hypot(cx - fit_x, cy - fit_y) > self.curve_thresh:
                self.accepted.pop()
                return None

        return (cx, cy)


class SimpleSmoother:
    """Coasts through brief single-frame dropouts using the last known position."""
    def __init__(self, max_hold_frames=3):
        self.last_pos = None
        self.hold_count = 0
        self.max_hold_frames = max_hold_frames

    def update(self, new_pos):
        if new_pos is None:
            if self.last_pos is not None and self.hold_count < self.max_hold_frames:
                self.hold_count += 1
                return self.last_pos, True
            return None, False
        self.last_pos = new_pos
        self.hold_count = 0
        return new_pos, False


def exposure_gamma(frames, target):
    """Gamma that moves the average brightness of this 3-frame group to `target`
    (0-1). Same gamma for all frames in the group so motion cues stay consistent."""
    mean = float(np.mean([cv.cvtColor(f, cv.COLOR_BGR2GRAY).mean() for f in frames])) / 255.0
    mean = min(max(mean, 0.02), 0.98)
    return float(np.clip(np.log(target) / np.log(mean), 0.4, 2.5))


def apply_gamma(frame, gamma):
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv.LUT(frame, lut)


# Look of the clip where detection WORKS (measured from working.mp4: LAB mean/std,
# sharpness). Every processed video is matched to this by default.
REFERENCE_PROFILE = dict(
    mean=np.array([53.01, -13.34, 17.99], dtype=np.float32),
    std=np.array([12.42, 7.67, 10.44], dtype=np.float32),
    sharp=920.6,
)


def letterbox_geometry(src_w, src_h, model_aspect):
    """Canvas size + offsets that pad the frame (no stretching) to the model's aspect."""
    if src_w / src_h < model_aspect:
        cw, ch = int(round(src_h * model_aspect)), src_h
    else:
        cw, ch = src_w, int(round(src_w / model_aspect))
    return cw, ch, (cw - src_w) // 2, (ch - src_h) // 2


def letterbox_frame(frame, cw, ch, x0, y0):
    canvas = np.full((ch, cw, 3), 114, dtype=np.uint8)
    canvas[y0:y0 + frame.shape[0], x0:x0 + frame.shape[1]] = frame
    return canvas


# ---------------------------------------------------------------------------
# Reference matching: make every video look like the videos where detection works
# ---------------------------------------------------------------------------
def sample_frames(path, n=15, width=640):
    """Evenly spaced frames from a video, downscaled for fast statistics."""
    cap = cv.VideoCapture(path)
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    out = []
    if total <= 0:
        cap.release()
        return out
    for idx in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        if w > width:
            f = cv.resize(f, (width, int(h * width / w)), interpolation=cv.INTER_AREA)
        out.append(f)
    cap.release()
    return out


def video_profile(paths):
    """Look statistics pooled over one or more videos:
    LAB mean/std (brightness, contrast, colour) and sharpness (Laplacian variance)."""
    if isinstance(paths, str):
        paths = [paths]
    labs, sharps = [], []
    for p in paths:
        frames = sample_frames(p)
        if not frames:
            raise RuntimeError(f"Could not read frames from {p}")
        for f in frames:
            lab = cv.cvtColor(f.astype(np.float32) / 255.0, cv.COLOR_BGR2LAB)
            labs.append(lab.reshape(-1, 3))
            sharps.append(cv.Laplacian(cv.cvtColor(f, cv.COLOR_BGR2GRAY), cv.CV_64F).var())
    labs = np.concatenate(labs, axis=0)
    return dict(mean=labs.mean(axis=0), std=labs.std(axis=0) + 1e-6,
                sharp=float(np.mean(sharps)))


class LookMatcher:
    """Per-VIDEO colour/brightness/contrast/sharpness matching to a reference profile.
    Parameters are fixed for the whole video (not per frame) so the 3-frame motion
    cues the model relies on stay consistent."""
    def __init__(self, ref, target, strength=1.0, sharpen=True, clahe=False):
        self.ref, self.tgt = ref, target
        self.strength = strength
        ratio = np.clip(ref['std'] / target['std'], 0.5, 2.5)
        self.gain = 1.0 + strength * (ratio - 1.0)
        self.shift = strength * (ref['mean'] - target['mean'])
        self.tgt_mean = target['mean']
        # sharpness: only ever ADD sharpening (never blur) when target is softer than reference
        sr = ref['sharp'] / max(target['sharp'], 1e-6)
        self.amount = float(np.clip(0.6 * (sr - 1.0), 0.0, 1.2)) if sharpen else 0.0
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None

    def describe(self):
        return (f"LAB mean {np.round(self.tgt_mean, 1).tolist()} -> {np.round(self.ref['mean'], 1).tolist()}, "
                f"contrast gain {np.round(self.gain, 2).tolist()}, sharpen amount {self.amount:.2f}")

    def __call__(self, frame):
        lab = cv.cvtColor(frame.astype(np.float32) / 255.0, cv.COLOR_BGR2LAB)
        lab = (lab - self.tgt_mean) * self.gain + self.tgt_mean + self.shift
        lab[..., 0] = np.clip(lab[..., 0], 0, 100)
        lab[..., 1:] = np.clip(lab[..., 1:], -127, 127)
        if self.clahe is not None:
            l8 = (lab[..., 0] * 2.55).clip(0, 255).astype(np.uint8)
            lab[..., 0] = self.clahe.apply(l8).astype(np.float32) / 2.55
        out = cv.cvtColor(lab, cv.COLOR_LAB2BGR)
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        if self.amount > 0:
            blur = cv.GaussianBlur(out, (0, 0), 1.5)
            out = cv.addWeighted(out, 1.0 + self.amount, blur, -self.amount, 0)
        return out


def open_video_writer(path, fps, w, h):
    out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*'avc1'), fps, (w, h))
    if out.isOpened():
        return out, path
    print("avc1 failed, trying mp4v fallback...")
    out = cv.VideoWriter(path, cv.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if out.isOpened():
        return out, path
    print("mp4v also failed, trying XVID with .avi output...")
    fallback_path = path.rsplit('.', 1)[0] + '.avi'
    out = cv.VideoWriter(fallback_path, cv.VideoWriter_fourcc(*'XVID'), fps, (w, h))
    return out, fallback_path


def parse_opt():
    parser = ArgumentParser()
    parser.add_argument('video', type=str, default='video.mp4', help='Path to video.')
    parser.add_argument('--save_path', type=str, default='predicted.mp4', help='Path to result video.')
    parser.add_argument('--weights', type=str, default='weights', help='Path to trained model weights.')
    parser.add_argument('--sequence_length', type=int, default=3, help='Length of the images sequence used as X.')
    parser.add_argument('--image_size', type=int, nargs=2, default=[512, 1024], help='Size of the images used for training (y, x).')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cpu, cuda, mps).')
    parser.add_argument('--one_output_frame', action='store_true', help='Demand only one output frame instead of three.')
    parser.add_argument('--grayscale', action='store_true', help='Use grayscale images instead of RGB.')
    parser.add_argument('--visualize', action='store_true', help='Display the predictions in real time.')
    parser.add_argument('--waitBetweenFrames', type=int, default=100, help='Wait time in milliseconds between frames.')
    parser.add_argument('--brightness_thresh', type=float, default=0.7, help='Result heatmap pixel brightness threshold')
    parser.add_argument('--debug', action='store_true', help='Print max heatmap confidence per frame')
    parser.add_argument('--jump_thresh', type=int, default=100, help='Max px jump frame-to-frame before rejecting as an error.')
    parser.add_argument('--window_size', type=int, default=7, help='Sliding window size for curve-fit outlier rejection.')
    parser.add_argument('--curve_thresh', type=int, default=50, help='Max px deviation from the fitted curve before rejecting.')
    parser.add_argument('--max_hold_frames', type=int, default=3, help='How many frames to coast on last known position during a dropout.')
    parser.add_argument('--min_circularity', type=float, default=0.35, help='Min roundness (0-1) for a candidate to be accepted — filters shoe/toe/pad false positives.')
    parser.add_argument('--positions_csv', type=str, default=None, help='Where to save per-frame ball positions (default: next to save_path, same name .csv). Used by review_impact.py.')
    parser.add_argument('--target_brightness', type=float, default=0.0, help='If >0 (e.g. 0.35), per-frame gamma moves the MODEL INPUT toward this average brightness (0-1). Helps on over-exposed clips. Output video is untouched.')
    parser.add_argument('--relative_thresh', type=float, default=0.0, help='If >0 (e.g. 0.5), threshold = this x the frame heatmap peak (never above --brightness_thresh, never below 0.02). Helps when the model is unsure on unfamiliar footage.')
    parser.add_argument('--reference_video', type=str, nargs='+', default=None, help='One or more videos where detection WORKS. Every processed video is matched to their look (brightness, contrast, colour, sharpness) before going into the model.')
    parser.add_argument('--no_match', action='store_true', help='Turn OFF the automatic look-matching to the built-in reference (working.mp4).')
    parser.add_argument('--fit', type=str, default='auto', choices=['auto', 'native', 'stretch', 'letterbox'], help="How a video that is not ~16:9 (e.g. a portrait phone clip) is fed to the model. 'auto' = 'native' for such videos: keep the video's own shape and scale it so the long side is 1024 px (same ball size the model was trained on, ball stays round). 'letterbox' pads instead (ball ends up smaller). 'stretch' = old behaviour, squash to --image_size.")
    parser.add_argument('--match_strength', type=float, default=1.0, help='0 = no matching, 1 = full match to the reference (default).')
    parser.add_argument('--no_sharpen', action='store_true', help='Disable the sharpness-matching step.')
    parser.add_argument('--clahe', action='store_true', help='Extra local-contrast boost (CLAHE) on the model input. Off by default; the model never saw this look in training.')
    parser.add_argument('--save_matched', type=str, default=None, help='Also write the adjusted frames the model actually sees to this video, so you can inspect them.')
    parser.add_argument('--no_smart', action='store_true', help='Use the old frame-by-frame filters instead of the whole-clip path finder (smart_track.py).')
    parser.add_argument('--sensitivity', type=str, default='normal', choices=['normal', 'high'], help="Smart mode: 'high' accepts weaker/shorter sightings (more marks, a few more false ones).")
    parser.add_argument('--debug_video', type=str, default=None, help='Smart mode: also write a video showing every candidate considered, with scores.')
    opt = parser.parse_args()
    opt.smart = not opt.no_smart
    return opt

if __name__ == '__main__':
    opt = parse_opt()
    opt.dropout = 0
    device = torch.device(opt.device)
    model = TrackNet(opt).to(device)
    model.load(opt.weights, device = opt.device)
    model.eval()

    cap = cv.VideoCapture(opt.video)
    videoEndReached = False

    fps = cap.get(cv.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        print(f"Warning: source video reported invalid fps ({fps}), defaulting to 25")
        fps = 25
    src_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    Path(opt.save_path).parent.mkdir(parents=True, exist_ok=True)
    out, actual_save_path = open_video_writer(opt.save_path, fps, src_w, src_h)
    if not out.isOpened():
        raise RuntimeError("Could not open any video writer — check your OpenCV codec support.")
    print(f"Writing predictions to: {actual_save_path}")

    matcher = None
    matched_out = None
    ref_profile = None
    if opt.reference_video:
        print("Building reference profile from:", ", ".join(opt.reference_video))
        ref_profile = video_profile(opt.reference_video)
    elif not opt.no_match:
        ref_profile = REFERENCE_PROFILE
    if ref_profile is not None:
        tgt_profile = video_profile(opt.video)
        matcher = LookMatcher(ref_profile, tgt_profile, strength=opt.match_strength,
                              sharpen=not opt.no_sharpen, clahe=opt.clahe)
        print("Matching this video to reference:", matcher.describe())
    elif opt.clahe:
        matcher = LookMatcher(dict(mean=np.zeros(3), std=np.ones(3), sharp=1.0),
                              dict(mean=np.zeros(3), std=np.ones(3), sharp=1.0),
                              sharpen=False, clahe=True)
    model_aspect = opt.image_size[1] / opt.image_size[0]
    odd_shape = abs(src_w / src_h - 16 / 9) > 0.25
    use_lb = (opt.fit == 'letterbox')
    infer_size = tuple(opt.image_size)          # (height, width) fed to the network
    if opt.fit == 'native' or (opt.fit == 'auto' and odd_shape):
        # keep the real aspect ratio; long side = the model's trained long side (1024)
        long_side = max(opt.image_size)
        k = long_side / max(src_w, src_h)
        short_side = max(32, int(round(min(src_w, src_h) * k / 32.0)) * 32)
        infer_size = (long_side, short_side) if src_h >= src_w else (short_side, long_side)
        print(f"Video is {src_w}x{src_h}: feeding the model at {infer_size[1]}x{infer_size[0]} (native shape, ball keeps its size and shape).")
    if use_lb:
        cw, ch, lb_x0, lb_y0 = letterbox_geometry(src_w, src_h, model_aspect)
        print(f"Video is {src_w}x{src_h}: padding to {cw}x{ch} instead of stretching (ball keeps its shape).")
    print(f"Video fps: {fps:.1f}  (training clips were ~60 fps; a 30 fps clip moves the ball twice as far per frame)")
    if opt.save_matched:
        Path(opt.save_matched).parent.mkdir(parents=True, exist_ok=True)
        matched_out, matched_path = open_video_writer(opt.save_matched, fps, src_w, src_h)
        print(f"Writing matched (model-input) video to: {matched_path}")

    traj_smoother = TrajectorySmoother(opt.jump_thresh, opt.window_size, opt.curve_thresh)
    hold_smoother = SimpleSmoother(opt.max_hold_frames)

    csv_path = opt.positions_csv or str(Path(opt.save_path).with_suffix('.csv'))
    positions = []  # rows: frame, x, y, source (0 = detected, 1 = coasted)

    frame_count = 0
    detections_found = 0
    smart_scale = min(1.0, st.PROC_LONG_SIDE / float(max(src_w, src_h)))   # same as smart_track.read_video
    tn_peaks = []        # smart mode: TrackNet heatmap peaks per frame, in analysis-resolution pixels

    while cap.isOpened():
        frames = []
        for _ in range(opt.sequence_length):
            ret,frame = cap.read()
            if not ret:
                videoEndReached = True
                break
            frames.append(frame)

        if videoEndReached:
            break

        frames_torch = []
        model_frames = frames
        if matcher is not None:
            model_frames = [matcher(f) for f in frames]
            if matched_out is not None:
                for mf in model_frames:
                    matched_out.write(mf)
        if opt.target_brightness > 0:
            g = exposure_gamma(model_frames, opt.target_brightness)
            model_frames = [apply_gamma(f, g) for f in model_frames]

        for frame in model_frames:
            if use_lb:
                frame = letterbox_frame(frame, cw, ch, lb_x0, lb_y0)
            frame_torch = torch.tensor(frame).permute(2, 0, 1).float().to(device) / 255
            frame_torch = torchvision.transforms.functional.resize(frame_torch, list(infer_size))
            frames_torch.append(frame_torch)

        frames_torch = torch.cat(frames_torch, dim=0).unsqueeze(0)

        pred = model(frames_torch)
        pred = pred[0,:,:,:].detach().cpu().numpy()

        for i in range(opt.sequence_length):
            pred_frame = pred[i,:,:]
            if use_lb:
                sx, sy = pred_frame.shape[1] / cw, pred_frame.shape[0] / ch
                crop = pred_frame[int(round(lb_y0 * sy)):int(round((lb_y0 + src_h) * sy)),
                                  int(round(lb_x0 * sx)):int(round((lb_x0 + src_w) * sx))]
                pred_frame = cv.resize(crop, (frames[i].shape[1], frames[i].shape[0]), interpolation=cv.INTER_AREA)
            else:
                pred_frame = cv.resize(pred_frame, (frames[i].shape[1], frames[i].shape[0]), interpolation = cv.INTER_AREA)

            if opt.debug:
                print(f"Frame {frame_count}: heatmap max={pred_frame.max():.4f}, mean={pred_frame.mean():.4f}")

            thr = None
            if opt.relative_thresh > 0:
                thr = min(opt.brightness_thresh, max(0.02, opt.relative_thresh * float(pred_frame.max())))
            if opt.smart:
                # keep several heatmap peaks (not just the best one); the path finder decides later
                pw, ph = max(1, int(round(src_w * smart_scale))), max(1, int(round(src_h * smart_scale)))
                hm = cv.resize(pred_frame, (pw, ph), interpolation=cv.INTER_AREA).astype(np.float32)
                tn_peaks.append([(float(x), float(y), float(v)) for (x, y, v) in st._nms_peaks(hm, 5, 8) if v >= 0.08])
            raw_pos = get_ball_position(pred_frame, frames[i], opt, thr)
            filtered_pos = traj_smoother.update(raw_pos, frame_count)
            smoothed_pos, is_coasting = hold_smoother.update(filtered_pos)

            if smoothed_pos is not None:
                detections_found += 1
                cx, cy = int(smoothed_pos[0]), int(smoothed_pos[1])
                positions.append((frame_count, cx, cy, 1 if is_coasting else 0))
                color = (0, 165, 255) if is_coasting else (0, 255, 0)
                cv.circle(frames[i], (cx, cy), 15, color, 3)
                cv.drawMarker(frames[i], (cx, cy), (0, 0, 255), cv.MARKER_CROSS, 20, 2)

            if not opt.smart:
                out.write(frames[i])
            frame_count += 1

            if opt.visualize:
                cv.imshow('prediction', pred_frame)
                cv.imshow('original', frames[i])
                cv.waitKey(opt.waitBetweenFrames)

        if opt.visualize and cv.waitKey(10) & 0xFF == ord('q'):
            break

        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    if matched_out is not None:
        matched_out.release()
    cv.destroyAllWindows()
    if opt.smart:
        print("Smart mode: choosing the best ball path over the whole clip (TrackNet peaks + image analysis)...")
        small, s_fps, s_scale, _ = st.read_video(opt.video)
        extra = tn_peaks[:len(small)] + [[] for _ in range(max(0, len(small) - len(tn_peaks)))]
        res, cands = st.analyse(small, s_fps, s_scale, extra=extra, sensitivity=opt.sensitivity)
        actual_save_path, dbg_path = st.write_outputs(opt.video, fps, res, opt.save_path, csv_path,
                                                      cands=cands, scale=s_scale, debug_out=opt.debug_video)
        d = sum(1 for p in res if p and p[2] == 0)
        ip = sum(1 for p in res if p and p[2] == 1)
        print(f"Ball positions saved to: {csv_path}")
        print(f"Done — {len(res)} frames written to {actual_save_path}")
        print(f"Ball seen in {d} frames, bridged (hidden for a moment) in {ip}, not visible in {len(res) - d - ip}")
        if dbg_path:
            print(f"Debug video: {dbg_path}")
    else:
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 'x', 'y', 'source'])
            w.writerows(positions)
        print(f"Ball positions saved to: {csv_path}")
        print(f"Done — {frame_count} frames written to {actual_save_path}")
        print(f"Ball detected (including coasted) in {detections_found}/{frame_count} frames")