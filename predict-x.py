from argparse import ArgumentParser
from TrackNet import TrackNet
import torchvision
import torch
import cv2 as cv
import numpy as np
from pathlib import Path


class SimpleSmoother:
    """Coasts through brief single-frame dropouts and rejects implausible
    jumps (likely noise), without needing any changes to the model itself."""
    def __init__(self, max_jump=150, max_hold_frames=3):
        self.last_pos = None
        self.hold_count = 0
        self.max_jump = max_jump
        self.max_hold_frames = max_hold_frames

    def update(self, new_pos):
        if new_pos is None:
            if self.last_pos is not None and self.hold_count < self.max_hold_frames:
                self.hold_count += 1
                return self.last_pos, True  # coasting — not a fresh detection
            return None, False

        if self.last_pos is not None:
            dist = ((new_pos[0] - self.last_pos[0]) ** 2 + (new_pos[1] - self.last_pos[1]) ** 2) ** 0.5
            if dist > self.max_jump:
                if self.hold_count < self.max_hold_frames:
                    self.hold_count += 1
                    return self.last_pos, True
                return None, False

        self.last_pos = new_pos
        self.hold_count = 0
        return new_pos, False


def get_ball_position(img, opt, original_img_=None):
    ret, thresh = cv.threshold(img, opt.brightness_thresh, 1, 0)
    thresh = cv.convertScaleAbs(thresh)

    contours, hierarchy = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

    if len(contours) != 0:
        c = max(contours, key=cv.contourArea)
        x, y, w, h = cv.boundingRect(c)

        # find the actual peak-confidence pixel within the region, instead of
        # using the geometric center of the thresholded blob — this is the
        # model's true highest-confidence point, fixing the alignment offset
        roi = img[y:y+h, x:x+w]
        if roi.size > 0:
            peak_idx = np.unravel_index(np.argmax(roi), roi.shape)
            cy, cx = y + peak_idx[0], x + peak_idx[1]
        else:
            cx, cy = x + w // 2, y + h // 2

        return x, y, w, h, cx, cy
    return None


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
    parser.add_argument('--waitBetweenFrames', type=int, default=100, help='Wait time in milliseconds between showing frames predicted in one forward pass.')
    parser.add_argument('--brightness_thresh', type=float, default=0.7, help='Result heatmap pixel brightness threshold')
    parser.add_argument('--debug', action='store_true', help='Print max heatmap confidence per frame')
    parser.add_argument('--max_jump', type=int, default=150, help='Max pixels the ball can move frame-to-frame to be trusted (smoothing).')
    parser.add_argument('--max_hold_frames', type=int, default=3, help='How many frames to coast on last known position during a dropout.')
    opt = parser.parse_args()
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

    smoother = SimpleSmoother(max_jump=opt.max_jump, max_hold_frames=opt.max_hold_frames)

    frame_count = 0
    detections_found = 0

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
        for frame in frames:
            frame_torch = torch.tensor(frame).permute(2, 0, 1).float().to(device) / 255
            frame_torch = torchvision.transforms.functional.resize(frame_torch, opt.image_size)
            frames_torch.append(frame_torch)

        frames_torch = torch.cat(frames_torch, dim=0).unsqueeze(0)

        pred = model(frames_torch)
        pred = pred[0,:,:,:].detach().cpu().numpy()

        for i in range(opt.sequence_length):
            pred_frame = pred[i,:,:]
            pred_frame = cv.resize(pred_frame, (frames[i].shape[1], frames[i].shape[0]), interpolation = cv.INTER_AREA)

            if opt.debug:
                print(f"Frame {frame_count}: heatmap max={pred_frame.max():.4f}, mean={pred_frame.mean():.4f}")

            result = get_ball_position(pred_frame, opt)
            raw_pos = (result[4], result[5]) if result is not None else None
            smoothed_pos, is_coasting = smoother.update(raw_pos)

            if smoothed_pos is not None:
                detections_found += 1
                cx, cy = int(smoothed_pos[0]), int(smoothed_pos[1])
                color = (0, 165, 255) if is_coasting else (0, 255, 0)  # orange = coasted, green = real detection
                cv.circle(frames[i], (cx, cy), 15, color, 3)
                cv.drawMarker(frames[i], (cx, cy), (0, 0, 255), cv.MARKER_CROSS, 20, 2)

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
    cv.destroyAllWindows()
    print(f"Done — {frame_count} frames written to {actual_save_path}")
    print(f"Ball detected (including coasted) in {detections_found}/{frame_count} frames")