"""
review_impact.py  -  semi-manual LBW review on top of predict.py output.

Usage:
    python3 review_impact.py VIDEO.mp4 POSITIONS.csv

VIDEO.mp4      the ORIGINAL video (not the annotated one)
POSITIONS.csv  written by predict.py (same name as --save_path, .csv)

Workflow
  1. Stump calibration: step to a frame where the stumps are clear (a / d),
     then click 4 points: stump 1 top, stump 1 base, stump 2 top, stump 2 base
     (outer stumps; leg/off order does not matter). Press ENTER when done.
  2. Review: the tool suggests a BOUNCE frame and an IMPACT frame.
        y            accept both suggestions and compute
        b / i        set bounce / impact to the CURRENT frame
        left click   (paused) set the ball position on the current frame
                     (use this to correct a wrong or missing impact point)
        a / d        previous / next frame      , / .  jump 10 frames
        SPACE        play / pause               r  reset marks
        c            re-do stump calibration    s  save verdict image
        g            toggle broadcast-style graphics: white tracked path with ball
                     dots, blue predicted path, shaded stump box, WICKETS panel
        v            export the whole video with those graphics (<video>_review.mp4)
        q            quit
  3. Once bounce + impact are set, the video jumps to the impact frame and
     pauses, draws the line from bounce to impact, extends it to the stumps
     and shows HITTING / UMPIRE'S CALL / MISSING.

NOTE: single 2D camera projection = an INDICATOR, not DRS-grade.
"""
import csv
import sys
from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

WIN = 'LBW review'
BALL_RADIUS_RATIO = 0.157   # ball radius / stump-span (7.2cm ball vs 22.86cm stumps)
FIT_POINTS = 5              # points before impact used to fit the line
MAX_EXTRAPOLATE = 120       # frames to look ahead when solving for stumps


# ----------------------------------------------------------------- logic ----
def load_positions(path):
    """Returns dict frame -> (x, y, source). source: 0 detected, 1 coasted, 2 user."""
    pos = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            pos[int(row['frame'])] = (float(row['x']), float(row['y']), int(row['source']))
    return pos


def suggest_bounce_impact(pos):
    """Bounce = detected point with the largest y (lowest on screen) in the first
    ~75% of the track. Impact = last detected point before a long gap after the
    bounce, else the last detected point."""
    det = sorted(f for f, p in pos.items() if p[2] != 1)
    if len(det) < 4:
        return None, None
    cut = det[int(len(det) * 0.75)]
    cand = [f for f in det if f <= cut]
    bounce = max(cand, key=lambda f: pos[f][1])
    after = [f for f in det if f > bounce]
    if not after:
        return bounce, None
    impact = after[-1]
    for a, b in zip([bounce] + after[:-1], after):
        if b - a >= 6:          # ball vanished (pad contact / occlusion)
            impact = a
            break
    return bounce, impact


def fit_and_project(pos, bounce, impact, stumps):
    """Linear fit x(t), y(t) through the last FIT_POINTS points between bounce
    and impact, extrapolated until y reaches the stump mid-height.
    Returns dict or None."""
    pts = [(f, pos[f][0], pos[f][1]) for f in sorted(pos)
           if bounce <= f <= impact and pos[f][2] != 1]
    if len(pts) < 2:
        return None
    pts = pts[-FIT_POINTS:]
    t = np.array([p[0] for p in pts], float)
    x = np.array([p[1] for p in pts], float)
    y = np.array([p[2] for p in pts], float)
    kx = np.polyfit(t, x, 1)
    ky = np.polyfit(t, y, 1)

    (x1t, y1t), (x1b, y1b), (x2t, y2t), (x2b, y2b) = stumps
    y_target = (y1t + y1b + y2t + y2b) / 4.0
    if abs(ky[0]) < 1e-6:
        return None
    t_hit = (y_target - ky[1]) / ky[0]
    if t_hit < impact or t_hit > impact + MAX_EXTRAPOLATE:
        return None                 # ball not heading toward the stump line
    x_hit = np.polyval(kx, t_hit)

    # stump edges at y_target (interpolated along each stump's own line)
    def x_on(top, base):
        (xt, yt), (xb, yb) = top, base
        if abs(yb - yt) < 1e-6:
            return (xt + xb) / 2
        return xt + (xb - xt) * (y_target - yt) / (yb - yt)
    xa = x_on((x1t, y1t), (x1b, y1b))
    xb_ = x_on((x2t, y2t), (x2b, y2b))
    left, right = min(xa, xb_), max(xa, xb_)
    span = right - left
    r = span * BALL_RADIUS_RATIO

    if left + r <= x_hit <= right - r:
        verdict = 'HITTING'
    elif left - r <= x_hit <= right + r:
        verdict = "UMPIRE'S CALL"
    else:
        verdict = 'MISSING'
    return dict(kx=kx, ky=ky, t_impact=impact, t_hit=t_hit,
                hit=(x_hit, y_target), left=left, right=right, r=r,
                verdict=verdict)


# ------------------------------------------------------------------- UI -----
class Reviewer:
    def __init__(self, video, positions_csv):
        cap = cv.VideoCapture(video)
        self.fps = cap.get(cv.CAP_PROP_FPS) or 25
        self.frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            self.frames.append(f)
        cap.release()
        if not self.frames:
            sys.exit(f'Could not read any frames from {video}')
        self.video = video
        self.gfx = False
        self.pos = load_positions(positions_csv)
        self.n = len(self.frames)
        self.idx = 0
        self.playing = False
        self.stumps = None
        self.clicks = []
        self.mode = 'calibrate'
        self.bounce, self.impact = None, None
        self.sug_bounce, self.sug_impact = suggest_bounce_impact(self.pos)
        self.result = None
        cv.namedWindow(WIN, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(WIN, self.on_mouse)

    # ---- input
    def on_mouse(self, event, x, y, flags, param):
        if event != cv.EVENT_LBUTTONDOWN:
            return
        if self.mode == 'calibrate':
            if len(self.clicks) < 4:
                self.clicks.append((x, y))
        else:
            self.pos[self.idx] = (float(x), float(y), 2)   # user-corrected
            self.recompute()

    def recompute(self):
        self.result = None
        if self.stumps and self.bounce is not None and self.impact is not None:
            self.result = fit_and_project(self.pos, self.bounce, self.impact, self.stumps)

    def set_marks(self, bounce=None, impact=None):
        if bounce is not None:
            self.bounce = bounce
        if impact is not None:
            self.impact = impact
        if self.bounce is not None and self.impact is not None and self.impact > self.bounce:
            self.recompute()
            self.idx = self.impact
            self.playing = False

    # ---- drawing
    def draw(self):
        f = self.frames[self.idx].copy()
        h, w = f.shape[:2]

        if self.mode == 'calibrate':
            names = ['stump 1 TOP', 'stump 1 BASE', 'stump 2 TOP', 'stump 2 BASE']
            msg = (f'CALIBRATE: click {names[len(self.clicks)]}' if len(self.clicks) < 4
                   else 'Press ENTER to continue (or R to redo clicks)')
            self.text(f, msg, (20, 40), (0, 255, 255))
            self.text(f, 'a/d = change frame to find a clear view of the stumps',
                      (20, 75), (255, 255, 255), 0.6)
            for i, p in enumerate(self.clicks):
                cv.circle(f, p, 5, (0, 255, 255), -1)
                if i % 2 == 1:
                    cv.line(f, self.clicks[i - 1], p, (0, 255, 255), 2)
            return f

        if self.gfx:
            return self.draw_broadcast(self.idx)

        # stump box
        col = (255, 255, 0)
        if self.result:
            col = {'HITTING': (0, 0, 255), "UMPIRE'S CALL": (0, 165, 255),
                   'MISSING': (0, 200, 0)}[self.result['verdict']]
        if self.stumps:
            (a, b), (c, d) = (self.stumps[0], self.stumps[1]), (self.stumps[2], self.stumps[3])
            poly = np.array([a, b, d, c], np.int32)
            cv.polylines(f, [poly], True, col, 2)

        # ball trail up to current frame
        trail = [(fr, p) for fr, p in sorted(self.pos.items()) if fr <= self.idx]
        for fr, p in trail[-40:]:
            c = (0, 255, 0) if p[2] == 0 else ((0, 165, 255) if p[2] == 1 else (255, 0, 255))
            cv.circle(f, (int(p[0]), int(p[1])), 3, c, -1)
        if self.idx in self.pos:
            p = self.pos[self.idx]
            cv.circle(f, (int(p[0]), int(p[1])), 14, (0, 255, 0), 2)

        # bounce / impact markers
        for fr, label, c in ((self.bounce, 'BOUNCE', (255, 128, 0)),
                             (self.impact, 'IMPACT', (0, 0, 255))):
            if fr is not None and fr in self.pos and fr <= self.idx:
                x, y = int(self.pos[fr][0]), int(self.pos[fr][1])
                cv.circle(f, (x, y), 10, c, 3)
                cv.putText(f, label, (x + 12, y - 8), cv.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

        # line + projection
        r = self.result
        if r and self.idx >= self.impact:
            pb = (int(np.polyval(r['kx'], self.bounce)), int(np.polyval(r['ky'], self.bounce)))
            pi = (int(np.polyval(r['kx'], self.impact)), int(np.polyval(r['ky'], self.impact)))
            ph = (int(r['hit'][0]), int(r['hit'][1]))
            cv.line(f, pb, pi, (0, 255, 0), 3)            # tracked part
            cv.line(f, pi, ph, col, 3, cv.LINE_AA)        # predicted part
            cv.circle(f, ph, max(4, int(r['r'])), col, 2)
            cv.line(f, (int(r['left']), ph[1] - 40), (int(r['left']), ph[1] + 40), col, 1)
            cv.line(f, (int(r['right']), ph[1] - 40), (int(r['right']), ph[1] + 40), col, 1)
            self.text(f, f"PROJECTED: {r['verdict']}", (20, 50), col, 1.2, 3)
            self.text(f, 'single-camera 2D indicator, not DRS-grade',
                      (20, 82), (255, 255, 255), 0.55)
        elif self.bounce is not None and self.impact is not None and not r:
            self.text(f, 'No projection: ball not heading toward stump line / too few points',
                      (20, 50), (0, 0, 255), 0.7)

        # status
        st = f'frame {self.idx}/{self.n - 1}  bounce={self.bounce}  impact={self.impact}'
        sg = f'suggested: bounce={self.sug_bounce} impact={self.sug_impact}  (y = accept)'
        self.text(f, st, (20, h - 50), (255, 255, 255), 0.6)
        self.text(f, sg, (20, h - 20), (200, 200, 200), 0.6)
        return f

    def draw_broadcast(self, idx):
        f = self.frames[idx].copy()
        h, w = f.shape[:2]
        s = w / 772.0
        white, blue = (255, 255, 255), (255, 90, 10)
        r = self.result

        if self.stumps:
            a, b, c, d = self.stumps
            ov = f.copy()
            cv.fillPoly(ov, [np.array([a, b, d, c], np.int32)], (170, 200, 0))
            f = cv.addWeighted(ov, 0.5, f, 0.5, 0)

        if self.bounce is not None and self.impact is not None:
            lo, hi = self.bounce, min(idx, self.impact)
        else:
            lo, hi = max(0, idx - 40), idx
        pts = [(int(p[0]), int(p[1])) for fr, p in sorted(self.pos.items())
               if lo <= fr <= hi and p[2] != 1]
        if len(pts) > 1:
            cv.polylines(f, [np.array(pts, np.int32)], False, white, max(2, int(5 * s)), cv.LINE_AA)
        rad = max(3, int(6 * s))
        for p in pts:
            cv.circle(f, p, rad + 2, blue, -1, cv.LINE_AA)
            cv.circle(f, p, rad, white, -1, cv.LINE_AA)

        if r and idx >= self.impact:
            pi = (int(np.polyval(r['kx'], self.impact)), int(np.polyval(r['ky'], self.impact)))
            ph = (int(r['hit'][0]), int(r['hit'][1]))
            cv.line(f, pi, ph, blue, max(3, int(7 * s)), cv.LINE_AA)
            cv.circle(f, ph, max(4, int(r['r'])), white, max(1, int(2 * s)), cv.LINE_AA)
            col = {'HITTING': (0, 0, 220), "UMPIRE'S CALL": (0, 140, 255),
                   'MISSING': (0, 170, 0)}[r['verdict']]
            self.panel(f, 'WICKETS', r['verdict'], col, int(30 * s), int(150 * s), s)
        return f

    @staticmethod
    def panel(img, title, value, color, x, y, s):
        bw, bh = int(140 * s), int(28 * s)
        for i, (label, bg) in enumerate(((title, (50, 100, 0)), (value, color))):
            y0 = y + i * bh
            cv.rectangle(img, (x, y0), (x + bw, y0 + bh), bg, -1)
            cv.rectangle(img, (x, y0), (x + bw, y0 + bh), (255, 255, 255), 1)
            (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.55 * s, 2)
            cv.putText(img, label, (x + (bw - tw) // 2, y0 + (bh + th) // 2),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55 * s, (255, 255, 255), 2, cv.LINE_AA)

    def export_video(self):
        if self.result is None:
            print('Set bounce + impact first (y / b / i) so there is a projection to draw.')
            return
        h, w = self.frames[0].shape[:2]
        out = str(Path(self.video).with_name(Path(self.video).stem + '_review.mp4'))
        vw = cv.VideoWriter(out, cv.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
        for i in range(self.n):
            vw.write(self.draw_broadcast(i))
        vw.release()
        print('Saved', out)

    @staticmethod
    def text(img, s, org, color, scale=0.8, thick=2):
        cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv.LINE_AA)
        cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv.LINE_AA)

    # ---- main loop
    def run(self):
        while True:
            cv.imshow(WIN, self.draw())
            k = cv.waitKey(40 if self.playing else 20) & 0xFF
            if self.playing:
                self.idx += 1
                if self.idx >= self.n:
                    self.idx = self.n - 1
                    self.playing = False
            if k == 255:
                continue
            ch = chr(k) if k < 128 else ''
            if ch == 'q':
                break
            if ch == 'a':
                self.idx = max(0, self.idx - 1)
            elif ch == 'd':
                self.idx = min(self.n - 1, self.idx + 1)
            elif ch == ',':
                self.idx = max(0, self.idx - 10)
            elif ch == '.':
                self.idx = min(self.n - 1, self.idx + 10)
            elif ch == ' ' and self.mode == 'review':
                self.playing = not self.playing
            elif self.mode == 'calibrate':
                if ch == 'r':
                    self.clicks = []
                elif k in (13, 10) and len(self.clicks) == 4:
                    self.stumps = list(self.clicks)
                    self.mode = 'review'
                    self.idx = 0
            else:
                if ch == 'y' and self.sug_bounce is not None and self.sug_impact is not None:
                    self.set_marks(self.sug_bounce, self.sug_impact)
                elif ch == 'b':
                    self.set_marks(bounce=self.idx)
                elif ch == 'i':
                    self.set_marks(impact=self.idx)
                elif ch == 'r':
                    self.bounce = self.impact = None
                    self.result = None
                elif ch == 'c':
                    self.mode, self.clicks, self.stumps = 'calibrate', [], None
                    self.result = None
                elif ch == 'g':
                    self.gfx = not self.gfx
                elif ch == 'v':
                    self.export_video()
                elif ch == 's':
                    out = str(Path(self.video).with_name(Path(self.video).stem + f'_verdict_{self.idx}.png'))
                    cv.imwrite(out, self.draw())
                    print('Saved', out)
        cv.destroyAllWindows()


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('positions_csv')
    a = ap.parse_args()
    Reviewer(a.video, a.positions_csv).run()
