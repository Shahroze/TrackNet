"""
smart_track.py  -  find the ball the way a person does: by looking at the WHOLE clip.

A person does not decide frame by frame. They notice small bright round things,
keep the ones that MOVE, and then pick the one that forms a smooth, physically
sensible path from the bowler's hand to the batsman. This file does the same:

  1. CANDIDATES  every frame: small bright blobs that are moving (top-hat x 3-frame
                 difference x roundness).  Optional: peaks from a TrackNet heatmap.
  2. GLOBAL PATH one dynamic-programming pass over ALL frames chooses the single best
                 chain of candidates (speed limit, smooth acceleration, allowed gaps).
  3. FILL        short gaps (pad contact, blur) are bridged with a fitted curve and
                 marked as 'interpolated'.

No training, no GPU. Works on any camera / frame rate / aspect ratio because it
works in "ball-sized" units measured from the video itself.
"""
import csv
from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

PROC_LONG_SIDE = 960          # frames are analysed with their long side at this size


# ------------------------------------------------------------------ video io --
def read_video(path, long_side=PROC_LONG_SIDE):
    """Returns (small_frames, fps, scale, (width, height)). Only the down-scaled copies are
    kept in memory; the full-size frames are re-read when the output video is written."""
    cap = cv.VideoCapture(path)
    fps = cap.get(cv.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, long_side / float(max(W, H))) if W and H else 1.0
    small = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        small.append(cv.resize(f, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) if scale < 1 else f.copy())
    cap.release()
    return small, fps, scale, (W, H)


# ---------------------------------------------------------------- candidates --
def _nms_peaks(score, k, radius):
    """Top-k local maxima of a 2-D map with a minimum spacing."""
    s = score.copy()
    out = []
    h, w = s.shape
    for _ in range(k):
        idx = int(np.argmax(s))
        v = float(s.flat[idx])
        if v <= 0:
            break
        y, x = divmod(idx, w)
        out.append((x, y, v))
        s[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = 0
    return out


def blob_shape(gray, x, y, r=9):
    """Roundness + size of the bright blob at (x, y). Returns (elongation, diameter_px)."""
    h, w = gray.shape
    x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
    p = gray[y0:y1, x0:x1].astype(np.float32)
    if p.size < 9:
        return 9.0, 0.0
    bg = np.percentile(p, 25)
    pk = p.max()
    if pk - bg < 8:
        return 9.0, 0.0
    m = (p > bg + 0.5 * (pk - bg)).astype(np.uint8)
    n, lab, stats, cent = cv.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 9.0, 0.0
    # component containing the brightest pixel
    py, px = np.unravel_index(int(np.argmax(p)), p.shape)
    li = lab[py, px]
    if li == 0:
        li = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == li)
    area = len(xs)
    if area < 3:
        return 9.0, float(np.sqrt(area))
    cov = np.cov(np.vstack([xs, ys]).astype(np.float32)) + np.eye(2) * 1e-3
    ev = np.sort(np.linalg.eigvalsh(cov))
    elong = float(np.sqrt(ev[1] / max(ev[0], 1e-3)))
    return elong, float(2 * np.sqrt(area / np.pi))


def align_to_next(gray, i, j):
    """Shift (dx, dy) of frame j relative to frame i (pan/tilt), by phase correlation."""
    (dx, dy), resp = cv.phaseCorrelate(gray[i].astype(np.float32), gray[j].astype(np.float32))
    return dx, dy


def shifted(img, dx, dy):
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def isolation(gray, x, y, diam):
    """A ball in the air sits on a plain background (grass / pitch / sky). A shoe, glove
    or shirt highlight sits next to legs, bats and shadows. Measure how plain the ring
    around the blob is and how much brighter the blob is than that ring."""
    h, w = gray.shape
    r_in = max(3.0, diam * 0.9 + 1.5)
    r_out = diam * 1.9 + 5.0
    R = int(r_out) + 1
    x0, x1, y0, y1 = max(0, x - R), min(w, x + R + 1), max(0, y - R), min(h, y + R + 1)
    p = gray[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    ring = p[(d >= r_in) & (d <= r_out)]
    core = p[d <= max(1.5, diam * 0.35)]
    if ring.size < 12 or core.size < 1:
        return 0.0
    # robust spread of the ring (ignore the 15% most extreme pixels)
    lo, hi = np.percentile(ring, [10, 90])
    spread = float(hi - lo)
    contrast = float(core.mean() - np.median(ring))
    iso = float(np.clip(1.15 - spread / 28.0, 0.03, 1.0))
    con = float(np.clip(contrast / 55.0, 0.0, 1.0))
    return iso * con


def similarity(gray_t, gray_u):
    """2x3 matrix M mapping points of frame u onto frame t (pan/tilt/zoom of the camera), or None."""
    h_, w_ = gray_t.shape
    # features only from the real scene: never from the scoreboard band or the corner logos,
    # which stay fixed on screen and would make the camera look like it never moves
    fmask = np.full((h_, w_), 255, np.uint8)
    fmask[int(h_ * 0.80):, :] = 0
    fmask[: int(h_ * 0.14), : int(w_ * 0.22)] = 0
    fmask[: int(h_ * 0.06), :] = 0
    p0 = cv.goodFeaturesToTrack(gray_t, maxCorners=400, qualityLevel=0.01, minDistance=7, blockSize=5, mask=fmask)
    if p0 is None or len(p0) < 20:
        return None
    p1, st_, _ = cv.calcOpticalFlowPyrLK(gray_t, gray_u, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st_.ravel() == 1
    if ok.sum() < 20:
        return None
    M, inl = cv.estimateAffinePartial2D(p1[ok], p0[ok], method=cv.RANSAC, ransacReprojThreshold=1.5)
    if M is None or inl is None or inl.sum() < 15:
        return None
    return M


def scene_transforms(gray):
    """For every frame, a 3x3 matrix taking its pixel coordinates into the coordinates of frame 0,
    so that anything fixed to the ground (crease lines, logos painted on grass) stays put even
    while the broadcast camera pans and zooms."""
    T = [np.eye(3)]
    for t in range(1, len(gray)):
        M = similarity(gray[t - 1], gray[t])          # frame t -> frame t-1
        M3 = np.vstack([M, [0, 0, 1]]) if M is not None else np.eye(3)
        T.append(T[-1] @ M3)
    return T


def to_scene(T, x, y):
    v = T @ np.array([x, y, 1.0])
    return float(v[0]), float(v[1])


def warp_to(gray_t, gray_u):
    """Warp frame u so that the SCENE lines up with frame t. Handles pan, tilt AND zoom
    (similarity transform from tracked features; people / the ball are outliers and ignored).
    Falls back to a pure shift when there are too few stable features."""
    h, w = gray_t.shape
    h_, w_ = gray_t.shape
    # features only from the real scene: never from the scoreboard band or the corner logos,
    # which stay fixed on screen and would make the camera look like it never moves
    fmask = np.full((h_, w_), 255, np.uint8)
    fmask[int(h_ * 0.80):, :] = 0
    fmask[: int(h_ * 0.14), : int(w_ * 0.22)] = 0
    fmask[: int(h_ * 0.06), :] = 0
    p0 = cv.goodFeaturesToTrack(gray_t, maxCorners=400, qualityLevel=0.01, minDistance=7, blockSize=5, mask=fmask)
    if p0 is not None and len(p0) >= 20:
        p1, st_, _ = cv.calcOpticalFlowPyrLK(gray_t, gray_u, p0, None, winSize=(21, 21), maxLevel=3)
        ok = st_.ravel() == 1
        if ok.sum() >= 20:
            M, inl = cv.estimateAffinePartial2D(p1[ok], p0[ok], method=cv.RANSAC, ransacReprojThreshold=1.5)
            if M is not None and inl is not None and inl.sum() >= 15:
                return cv.warpAffine(gray_u, M, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    dx, dy = cv.phaseCorrelate(gray_t.astype(np.float32), gray_u.astype(np.float32))[0]
    return shifted(gray_u.astype(np.float32), dx, dy)


def find_candidates(small, k=10, d_min=3.0, d_max=26.0, extra=None, banner_frac=0.82, fps=30.0):
    """Per-frame candidate list: [(x, y, score), ...] in processing-resolution pixels.

    extra: optional list (per frame) of [(x, y, score)] e.g. TrackNet heatmap peaks,
           coordinates already in the same (processing) resolution.
    """
    n = len(small)
    gray = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in small]
    h, w = gray[0].shape
    ker = cv.getStructuringElement(cv.MORPH_ELLIPSE, (int(d_max * 0.9) | 1, int(d_max * 0.9) | 1))
    # saturation: the ball is (nearly) white/grey, not a saturated colour
    sat = [cv.cvtColor(f, cv.COLOR_BGR2HSV)[..., 1] for f in small]

    def pop_out(g):
        """How much a small blob stands out from its OWN surroundings, in units of how busy
        those surroundings are (z-score). A ball on plain pitch scores high even though its
        absolute contrast is modest; a shoe next to a dark leg scores low."""
        I = g.astype(np.float32)
        best = None
        for d in (6, 10, 15):
            s1, s2 = d / 4.0, d * 1.0
            c1 = cv.GaussianBlur(I, (0, 0), s1)
            c2 = cv.GaussianBlur(I, (0, 0), s2)
            var = cv.GaussianBlur((I - c2) ** 2, (0, 0), s2)
            z = (c1 - c2) / (np.sqrt(var) + 6.0)
            best = z if best is None else np.maximum(best, z)
        return np.clip(best, 0, None)

    top = [pop_out(g) for g in gray]

    # Static map: pixels that (almost) never change over the whole clip are scoreboard,
    # logos, lines on the screen. The ball is never there for long, so we ignore them.
    stack = np.stack(gray[::max(1, n // 40)]).astype(np.float32)
    med = np.median(stack, axis=0)
    still = np.mean(np.abs(stack - med) < 12, axis=0)           # fraction of frames "same as median"
    static_mask = cv.dilate((still > 0.97).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # only trust it for pixels that are ALSO bright-edge structures, so empty grass is not excluded
    cands = []
    for t in range(n):
        a = gray[t].astype(np.float32)
        # compare with frames ~0.07 s before and after (not just +-1), after undoing the camera
        # pan/tilt: scene-fixed white things (crease lines, logos) look identical in all three and
        # score zero; the ball, which has moved on, stands out.
        dt = 1
        tp_, tn_ = t - dt, t + dt
        diffs = []
        for u in (tp_, tn_):
            if 0 <= u < n:
                g_u = warp_to(gray[t], gray[u]).astype(np.float32)
                diffs.append(np.abs(a - g_u))
        d_all = np.minimum(diffs[0], diffs[1]) if len(diffs) == 2 else (diffs[0] if diffs else np.zeros_like(a))
        mot = cv.GaussianBlur(d_all, (0, 0), 1.2)
        tp = top[t]
        whiteness = 1.0 - np.clip(cv.GaussianBlur(sat[t].astype(np.float32), (0, 0), 1.2) / 160.0, 0, 1)
        # must be moving (hard requirement), small-bright and whitish
        # motion is only a BONUS: a ball flying straight away from / toward the camera barely moves on screen
        s = np.clip(tp / 5.0, 0, 1.0) * (0.45 + 0.55 * np.clip(mot / 45.0, 0, 1.0)) * (0.4 + 0.6 * whiteness)
        s[static_mask & (tp > 1.5)] = 0
        s[int(h * banner_frac):, :] = 0          # scoreboard / caption band
        cands.append(_nms_peaks(s, k * 3, max(5, int(d_min * 2))))

    # normalise scores per video (robust), then shape-filter
    allv = np.array([c[2] for cs in cands for c in cs]) if any(cands) else np.array([1.0])
    ref = float(np.percentile(allv, 99.5)) + 1e-6
    out = []
    for t in range(n):
        keep = []
        for (x, y, v) in cands[t]:
            elong, diam = blob_shape(gray[t], x, y)
            if diam < d_min or diam > d_max or elong > 3.2:
                continue
            roundness = 1.0 / (1.0 + 0.35 * (elong - 1.0))
            iso = isolation(gray[t], int(x), int(y), diam)
            keep.append((float(x), float(y), min(1.0, v / ref) * roundness * (0.15 + 0.85 * iso)))
        keep.sort(key=lambda c: -c[2])
        keep = keep[:k]
        if extra is not None and extra[t]:
            for (ex, ey, es) in extra[t]:
                for i, (x, y, s) in enumerate(keep):
                    if np.hypot(ex - x, ey - y) <= 8.0:      # both methods agree -> much more believable
                        keep[i] = (x, y, min(1.0, max(s, es) + 0.25))
                        break
                else:
                    keep.append((float(ex), float(ey), float(es) * 0.9))   # only the network saw it
            keep.sort(key=lambda c: -c[2])
            keep = keep[:k + 4]
        out.append(keep)
    return out


# ------------------------------------------------------------------ DP path ---
def best_path(cands, vmax, miss_cost=0.04, accel_w=0.35, restart_cost=0.3, min_score=0.06, tau=0.14):
    """Second-order Viterbi over (previous, current) candidate pairs.

    State per frame: a candidate index, or MISS. Maximise total detection score while
    penalising missing frames, jerky motion and impossible speed.
    Returns list (per frame) of (x, y, score) or None.
    """
    n = len(cands)
    K = max((len(c) for c in cands), default=0) + 1           # last index = MISS
    pts = []
    for c in cands:
        a = np.full((K, 3), np.nan, np.float32)
        for i, (x, y, s) in enumerate(c):
            if s >= min_score:
                a[i] = (x, y, s)
        pts.append(a)

    NEG = -1e9
    # dp[(i,j)] best total ending with prev=i (frame t-1) and cur=j (frame t)
    dp = np.full((K, K), NEG, np.float64)
    back = [None] * n
    # t = 0 : prev is virtual MISS
    for j in range(K):
        if j == K - 1:
            dp[K - 1, j] = -miss_cost
        elif not np.isnan(pts[0][j, 0]):
            dp[K - 1, j] = float(pts[0][j, 2]) - tau
    back[0] = None
    hist = []
    for t in range(1, n):
        new = np.full((K, K), NEG, np.float64)
        arg = np.full((K, K), -1, np.int32)
        P0 = pts[t - 2] if t >= 2 else None
        P1 = pts[t - 1]
        P2 = pts[t]
        for j in range(K):                       # cur at t-1
            for k in range(K):                   # new at t
                p2 = P2[k]
                is_miss_k = (k == K - 1) or np.isnan(p2[0])
                if is_miss_k and k != K - 1:
                    continue
                gain = -miss_cost if is_miss_k else float(p2[2]) - tau
                best, bi = NEG, -1
                for i in range(K):               # prev at t-2
                    base = dp[i, j]
                    if base <= NEG / 2:
                        continue
                    cost = 0.0
                    p1 = P1[j]
                    j_miss = (j == K - 1) or np.isnan(p1[0])
                    if not is_miss_k and not j_miss:
                        d = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        if d > vmax:
                            continue
                        if t >= 2 and i != K - 1 and P0 is not None and not np.isnan(P0[i, 0]):
                            p0 = P0[i]
                            acc = float(np.hypot(p2[0] - 2 * p1[0] + p0[0], p2[1] - 2 * p1[1] + p0[1]))
                            cost += accel_w * min(acc / max(vmax * 0.5, 1.0), 2.0)
                        # a real ball moves: reward displacement a little, punish parking
                        if d < 1.0:
                            cost += 0.05
                    elif not is_miss_k and j_miss:
                        cost += restart_cost * 0.5   # re-acquiring after a gap
                    elif is_miss_k and not j_miss:
                        pass
                    v = base + gain - cost
                    if v > best:
                        best, bi = v, i
                if bi >= 0:
                    new[j, k] = best
                    arg[j, k] = bi
        dp = new
        back[t] = arg
    # backtrack
    j, k = np.unravel_index(int(np.argmax(dp)), dp.shape)
    states = [0] * n
    states[n - 1] = k
    if n >= 2:
        states[n - 2] = j
    for t in range(n - 1, 1, -1):
        i = back[t][states[t - 1], states[t]]
        states[t - 2] = int(i)
    res = []
    for t in range(n):
        s = states[t]
        if s == K - 1 or np.isnan(pts[t][s, 0]):
            res.append(None)
        else:
            res.append((float(pts[t][s, 0]), float(pts[t][s, 1]), float(pts[t][s, 2])))
    return res


def drop_slow(path, fps, min_speed):
    """Remove sightings that barely move relative to the last/next ~0.27 s.
    A ball in play always travels (even when flying straight away from the camera it
    drifts >100 px/s at 960 px analysis width). Helmet badges, gloves, logos and bails
    that merely jitter with a person do not."""
    n = len(path)
    h = max(2, int(round(0.135 * fps)))
    out = list(path)
    for t in range(n):
        if path[t] is None:
            continue
        lo = [u for u in range(max(0, t - h), t) if path[u] is not None]
        hi = [u for u in range(t + 1, min(n, t + h + 1)) if path[u] is not None]
        a = lo[0] if lo else t
        b = hi[-1] if hi else t
        if a == b:
            continue
        d = float(np.hypot(path[b][0] - path[a][0], path[b][1] - path[a][1]))
        speed = d / ((b - a) / fps)
        if speed < min_speed:
            out[t] = None
    return out


def prune_tracks(path, min_len=6, max_gap=3, min_disp=30.0, min_mean=0.12, split_dist=1e9):
    """Keep only stretches that behave like a ball:
       - seen over several frames (min_len), bridging tiny gaps (max_gap),
       - actually travels somewhere (min_disp px in analysis resolution) - a bright dot
         that never moves is a logo, a crease marker or a stump bail, not the ball,
       - reasonably confident on average (min_mean)."""
    n = len(path)
    idx = [t for t in range(n) if path[t] is not None]
    if not idx:
        return path
    groups, cur = [], [idx[0]]
    for t in idx[1:]:
        p0, p1 = path[cur[-1]], path[t]
        jump = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if t - cur[-1] <= max_gap + 1 and jump <= split_dist * (t - cur[-1]):
            cur.append(t)
        else:
            groups.append(cur)
            cur = [t]
    groups.append(cur)
    keep = set()
    for g in groups:
        pts = np.array([path[t][:2] for t in g])
        disp = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0))))
        mean = float(np.mean([path[t][2] for t in g]))
        if len(g) >= min_len and disp >= min_disp and mean >= min_mean:
            keep.update(g)
    return [path[t] if t in keep else None for t in range(n)]


def fill_gaps(path, max_gap=6, long_gap=None):
    """Bridge gaps where the ball was hidden (pad, bat, blur), marked source=1 (interpolated).
      - short gaps: straight line between last and next sighting;
      - longer gaps (up to long_gap): the ball is assumed to travel straight, hit something at one
        point, and travel straight again. If it kept its heading we draw one line; if it CHANGED
        direction (pad / bat / bounce) we find the corner where the line it was on meets the line
        it left on, and draw before -> corner -> after, with timing from the two speeds.
      Anything that is not believable is left empty: 'not visible' is the honest answer."""
    n = len(path)
    long_gap = long_gap or max_gap
    out = [None] * n
    det = [t for t in range(n) if path[t] is not None]
    for t in det:
        out[t] = (path[t][0], path[t][1], 0)

    def fit_dir(idx_list):
        """(unit heading, speed px/frame) from a few consecutive sightings."""
        if len(idx_list) < 2:
            return None, None
        i0, i1 = idx_list[0], idx_list[-1]
        d = np.array(path[i1][:2]) - np.array(path[i0][:2])
        L = float(np.linalg.norm(d))
        if L < 3 or i1 == i0:
            return None, None
        return d / L, L / (i1 - i0)

    for k, (a, b) in enumerate(zip(det[:-1], det[1:])):
        gap = b - a - 1
        if gap <= 0 or gap > long_gap:
            continue
        pa, pb = np.array(path[a][:2]), np.array(path[b][:2])
        if gap <= max_gap:
            for t in range(a + 1, b):
                u = (t - a) / float(b - a)
                p = pa + (pb - pa) * u
                out[t] = (float(p[0]), float(p[1]), 1)
            continue
        hb, vb = fit_dir(det[max(0, k - 3):k + 1])        # heading before the gap
        ha, va = fit_dir(det[k + 1:k + 5])                # heading after the gap
        link = pb - pa
        nl = float(np.linalg.norm(link))
        if nl < 3:
            continue
        link /= nl
        pts = [(a, pa), (b, pb)]                           # default: straight line
        if hb is not None and ha is not None and not (float(hb @ link) >= 0.6 and float(ha @ link) >= 0.6):
            # the ball changed direction in the gap: corner = where  pa + s*hb  meets  pb - r*ha
            A = np.array([[hb[0], ha[0]], [hb[1], ha[1]]])
            if abs(np.linalg.det(A)) >= 0.15:
                s, r = np.linalg.solve(A, pb - pa)
                reach = (gap + 1) * 1.3
                if 0 <= s <= reach * (vb or 1) and 0 <= r <= reach * (va or 1):
                    corner = pa + s * hb
                    t_c = a + (b - a) * (s / max(vb, 1e-6)) / ((s / max(vb, 1e-6)) + (r / max(va, 1e-6)))
                    pts = [(a, pa), (t_c, corner), (b, pb)]
        for t in range(a + 1, b):
            for (t0, p0), (t1, p1) in zip(pts[:-1], pts[1:]):
                if t0 <= t <= t1:
                    u = (t - t0) / float(max(t1 - t0, 1e-6))
                    p = p0 + (p1 - p0) * u
                    out[t] = (float(p[0]), float(p[1]), 1)
                    break
    return out


# --------------------------------------------------------------------- main ---
PRESETS = {
    # tau: how good a candidate must be to be worth keeping; min_len / min_disp / min_mean: what a
    # stretch must look like (frames seen, pixels travelled, average confidence) to count as the ball.
    'normal': dict(tau=0.14, min_len=6, min_disp=30.0, min_mean=0.12, min_speed=100.0),
    'high':   dict(tau=0.08, min_len=4, min_disp=18.0, min_mean=0.08, min_speed=90.0),
}


def analyse(small, fps, scale, extra=None, sensitivity='normal', k=10):
    """Run candidates -> global path -> cleanup on already-loaded small frames.
    Returns per-frame (x, y, source) in ORIGINAL-resolution coordinates, plus candidates."""
    h, w = small[0].shape[:2]
    cands = find_candidates(small, k=k, extra=extra, fps=fps)
    # speed limit in analysis pixels / frame
    vmax = 0.075 * max(w, h) * (60.0 / max(fps, 15.0))
    P = PRESETS[sensitivity]
    raw = best_path(cands, vmax=vmax, tau=P['tau'])
    # judge "does it travel?" in GROUND coordinates, so camera pan/zoom cannot make a fixed
    # crease mark or logo look like it is moving
    gray = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in small]
    T = scene_transforms(gray)
    sp = [None if p is None else (*to_scene(T[t], p[0], p[1]), p[2]) for t, p in enumerate(raw)]
    sp = drop_slow(sp, fps, P['min_speed'])
    sp = prune_tracks(sp, min_len=P['min_len'], min_disp=P['min_disp'], min_mean=P['min_mean'], split_dist=0.5 * vmax)
    path = [raw[t] if sp[t] is not None else None for t in range(len(raw))]
    filled = fill_gaps(path, max_gap=max(3, int(round(0.15 * fps))), long_gap=max(5, int(round(0.28 * fps))))
    res = [None if p is None else (p[0] / scale, p[1] / scale, p[2]) for p in filled]
    return res, cands


def track_video(path, k=10, extra=None, verbose=True, sensitivity='normal'):
    small, fps, scale, (W, H) = read_video(path)
    if not small:
        raise RuntimeError(f"Could not read any frames from {path}")
    n = len(small)
    if verbose:
        print(f"{path}: {n} frames, {W}x{H} @ {fps:.1f} fps (analysing at {small[0].shape[1]}x{small[0].shape[0]})")
    res, cands = analyse(small, fps, scale, extra=extra, sensitivity=sensitivity, k=k)
    if verbose:
        d = sum(1 for p in res if p and p[2] == 0)
        i = sum(1 for p in res if p and p[2] == 1)
        print(f"detected {d}, interpolated {i}, no ball {n - d - i}  (of {n} frames)")
    return fps, res, cands, scale


def open_writer(path, fps, w, h):
    for fourcc, p in (('avc1', path), ('mp4v', path), ('XVID', str(Path(path).with_suffix('.avi')))):
        out = cv.VideoWriter(p, cv.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if out.isOpened():
            return out, p
    raise RuntimeError("Could not open any video writer - check your OpenCV codec support.")


def write_outputs(video_in, fps, res, video_out, csv_out, trail=25, cands=None, scale=1.0, debug_out=None):
    """Re-reads the original video frame by frame, draws marker + trail, writes the CSV."""
    cap = cv.VideoCapture(video_in)
    W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    out, actual = open_writer(video_out, fps, W, H)
    dout = dpath = None
    if debug_out:
        dout, dpath = open_writer(debug_out, fps, W, H)
    rows, hist = [], []
    t = 0
    while True:
        ok, f = cap.read()
        if not ok or t >= len(res):
            break
        raw = f.copy() if dout is not None else None
        p = res[t]
        if p is not None:
            x, y, src = int(p[0]), int(p[1]), p[2]
            hist.append((t, x, y))
            col = (0, 255, 0) if src == 0 else (0, 165, 255)
            cv.circle(f, (x, y), 15, col, 3)
            cv.drawMarker(f, (x, y), (0, 0, 255), cv.MARKER_CROSS, 20, 2)
            rows.append((t, x, y, src))
        # trajectory so far (only joins consecutive sightings)
        pts = [(a, b, c) for (a, b, c) in hist if t - a <= trail]
        for (a0, x0, y0), (a1, x1, y1) in zip(pts[:-1], pts[1:]):
            if a1 - a0 <= 6:
                cv.line(f, (x0, y0), (x1, y1), (0, 255, 255), 2, cv.LINE_AA)
        out.write(f)
        if dout is not None:
            for r, (cx, cy, s) in enumerate((cands[t] if cands else [])[:6]):
                X, Y = int(cx / scale), int(cy / scale)
                col = (0, 0, 255) if r == 0 else (0, 200, 255)
                cv.circle(raw, (X, Y), 16, col, 2)
                cv.putText(raw, f"{s:.2f}", (X + 14, Y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            if res[t] is not None:
                cv.circle(raw, (int(res[t][0]), int(res[t][1])), 24, (0, 255, 0), 3)
            cv.putText(raw, f"frame {t}  (green = chosen, red/orange = candidates with score)", (15, 35),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            dout.write(raw)
        t += 1
    cap.release()
    out.release()
    if dout is not None:
        dout.release()
    with open(csv_out, 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['frame', 'x', 'y', 'source'])
        wr.writerows(rows)
    return actual, dpath


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--save_path', default='smart_out.mp4')
    ap.add_argument('--candidates', type=int, default=10)
    ap.add_argument('--sensitivity', choices=['normal', 'high'], default='normal',
                    help="'high' accepts weaker / shorter sightings: more frames marked, a few more false ones.")
    ap.add_argument('--debug_video', default=None,
                    help='Also write a video showing EVERY candidate the tracker considered (with scores).')
    a = ap.parse_args()
    fps, res, cands, scale = track_video(a.video, k=a.candidates, sensitivity=a.sensitivity)
    Path(a.save_path).parent.mkdir(parents=True, exist_ok=True)
    csv_path = str(Path(a.save_path).with_suffix('.csv'))
    actual, dpath = write_outputs(a.video, fps, res, a.save_path, csv_path, cands=cands, scale=scale, debug_out=a.debug_video)
    print('video    :', actual)
    print('positions:', csv_path, '  (open with review_impact.py)')
    if dpath:
        print('debug    :', dpath)
