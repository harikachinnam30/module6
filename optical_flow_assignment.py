import os
import cv2
import csv
import math
import argparse
import numpy as np


# -----------------------------
# Utility functions
# -----------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def bilinear_interpolate(img, x, y):
    """
    Bilinear interpolation for grayscale or color image.
    img: HxW or HxWxC
    x, y: floating point coordinates
    """
    h, w = img.shape[:2]

    if x < 0 or x >= w - 1 or y < 0 or y >= h - 1:
        return None

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    alpha = x - x0
    beta = y - y0

    Ia = img[y0, x0]
    Ib = img[y0, x1]
    Ic = img[y1, x0]
    Id = img[y1, x1]

    val = ((1 - alpha) * (1 - beta) * Ia +
           alpha * (1 - beta) * Ib +
           (1 - alpha) * beta * Ic +
           alpha * beta * Id)
    return val


def compute_gradients(prev_gray, next_gray):
    prev_f = prev_gray.astype(np.float32) / 255.0
    next_f = next_gray.astype(np.float32) / 255.0

    Ix = cv2.Sobel(prev_f, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(prev_f, cv2.CV_32F, 0, 1, ksize=3)
    It = next_f - prev_f
    return Ix, Iy, It


def lucas_kanade_point(prev_gray, next_gray, x, y, win_radius=4):
    """
    Solve Lucas-Kanade at a single point using least squares over a local window.
    Returns:
        u, v, residual, min_eig, cond_num
    """
    h, w = prev_gray.shape
    x = float(x)
    y = float(y)

    Ix, Iy, It = compute_gradients(prev_gray, next_gray)

    xi = int(round(x))
    yi = int(round(y))

    x0 = max(0, xi - win_radius)
    x1 = min(w - 1, xi + win_radius)
    y0 = max(0, yi - win_radius)
    y1 = min(h - 1, yi + win_radius)

    A = []
    b = []

    for yy in range(y0, y1 + 1):
        for xx in range(x0, x1 + 1):
            A.append([Ix[yy, xx], Iy[yy, xx]])
            b.append([-It[yy, xx]])

    A = np.array(A, dtype=np.float32)
    b = np.array(b, dtype=np.float32)

    ATA = A.T @ A
    eigvals = np.linalg.eigvals(ATA)
    eigvals = np.sort(np.real(eigvals))
    min_eig = float(eigvals[0]) if len(eigvals) > 0 else 0.0

    cond_num = float(np.linalg.cond(ATA)) if np.linalg.det(ATA) != 0 else np.inf

    if min_eig < 1e-6 or not np.isfinite(cond_num) or cond_num > 1e6:
        return None

    d = np.linalg.inv(ATA) @ A.T @ b
    u = float(d[0, 0])
    v = float(d[1, 0])

    residual = A @ d - b
    residual_norm = float(np.linalg.norm(residual))

    return u, v, residual_norm, min_eig, cond_num


def dense_flow_to_hsv(flow):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr, mag, ang


def draw_flow_arrows(frame, flow, step=16, scale=2.0):
    out = frame.copy()
    h, w = frame.shape[:2]
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx, fy = flow[y, x]
            end_point = (int(x + scale * fx), int(y + scale * fy))
            cv2.arrowedLine(out, (x, y), end_point, (0, 255, 0), 1, tipLength=0.3)
    return out


def read_video_segment(video_path, start_sec=0.0, duration_sec=30.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_sec * fps)
    end_frame = min(total_frames, int((start_sec + duration_sec) * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    while cap.isOpened():
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if pos >= end_frame:
            break
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames, fps


def save_video(frames, out_path, fps):
    if len(frames) == 0:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def select_good_points(gray, max_corners=20):
    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=10,
        blockSize=7
    )
    if pts is None:
        return np.empty((0, 2), dtype=np.float32)
    return pts.reshape(-1, 2)


def validate_tracking(prev_frame, next_frame, out_img_path, out_csv_path, title_prefix="video"):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    points = select_good_points(prev_gray, max_corners=20)

    if len(points) == 0:
        return []

    p0 = points.reshape(-1, 1, 2).astype(np.float32)

    p1_cv, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, p0, None)

    vis = np.hstack([prev_frame.copy(), next_frame.copy()])
    rows = []

    for i, (pt, ok) in enumerate(zip(points, st.reshape(-1))):
        x, y = pt
        if not ok:
            continue

        lk = lucas_kanade_point(prev_gray, next_gray, x, y, win_radius=4)
        if lk is None:
            continue

        u, v, residual_norm, min_eig, cond_num = lk
        pred_x = x + u
        pred_y = y + v

        actual_x, actual_y = p1_cv[i, 0]

        pred_err = math.sqrt((pred_x - actual_x) ** 2 + (pred_y - actual_y) ** 2)

        I_prev = bilinear_interpolate(prev_gray.astype(np.float32), x, y)
        I_next_same = bilinear_interpolate(next_gray.astype(np.float32), x, y)
        I_next_warped = bilinear_interpolate(next_gray.astype(np.float32), pred_x, pred_y)

        if I_prev is None or I_next_same is None or I_next_warped is None:
            continue

        brightness_err_before = float(abs(I_prev - I_next_same))
        brightness_err_after = float(abs(I_prev - I_next_warped))

        rows.append({
            "point_id": i,
            "x_t": x,
            "y_t": y,
            "pred_x_t1": pred_x,
            "pred_y_t1": pred_y,
            "actual_x_t1": float(actual_x),
            "actual_y_t1": float(actual_y),
            "prediction_error_px": pred_err,
            "brightness_error_before": brightness_err_before,
            "brightness_error_after": brightness_err_after,
            "residual_norm": residual_norm,
            "min_eigenvalue": min_eig,
            "condition_number": cond_num,
        })

        # draw on visualization
        pt1 = (int(round(x)), int(round(y)))
        pt2 = (int(round(pred_x)) + prev_frame.shape[1], int(round(pred_y)))
        pt3 = (int(round(actual_x)) + prev_frame.shape[1], int(round(actual_y)))

        cv2.circle(vis, pt1, 4, (0, 255, 255), -1)
        cv2.circle(vis, pt2, 4, (255, 0, 0), -1)   # predicted
        cv2.circle(vis, pt3, 4, (0, 0, 255), -1)   # actual
        cv2.line(vis, pt1, pt2, (255, 0, 0), 1)
        cv2.line(vis, pt1, pt3, (0, 0, 255), 1)

    cv2.putText(vis, f"{title_prefix}: left=frame t, right=frame t+1", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, "Blue: LK predicted, Red: actual tracked", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(out_img_path, vis)

    with open(out_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "point_id", "x_t", "y_t", "pred_x_t1", "pred_y_t1",
            "actual_x_t1", "actual_y_t1", "prediction_error_px",
            "brightness_error_before", "brightness_error_after",
            "residual_norm", "min_eigenvalue", "condition_number"
        ])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    return rows


def process_video(video_path, start_sec, duration_sec, out_dir, tag):
    print(f"[INFO] Processing {tag}: {video_path}")
    frames, fps = read_video_segment(video_path, start_sec=start_sec, duration_sec=duration_sec)
    if len(frames) < 2:
        raise RuntimeError(f"Not enough frames in video segment for {tag}")

    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

    hsv_vis_frames = []
    arrow_vis_frames = []
    stats_rows = []

    for i in range(len(frames) - 1):
        prev = gray_frames[i]
        nxt = gray_frames[i + 1]
        frame = frames[i]

        flow = cv2.calcOpticalFlowFarneback(
            prev, nxt, None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        hsv_vis, mag, ang = dense_flow_to_hsv(flow)
        arrow_vis = draw_flow_arrows(frame, flow, step=16, scale=2.0)

        hsv_vis_frames.append(hsv_vis)
        arrow_vis_frames.append(arrow_vis)

        stats_rows.append({
            "frame_idx": i,
            "mean_magnitude": float(np.mean(mag)),
            "std_magnitude": float(np.std(mag)),
            "mean_u": float(np.mean(flow[..., 0])),
            "mean_v": float(np.mean(flow[..., 1])),
            "max_magnitude": float(np.max(mag)),
        })

    save_video(hsv_vis_frames, os.path.join(out_dir, f"{tag}_flow_hsv.mp4"), fps)
    save_video(arrow_vis_frames, os.path.join(out_dir, f"{tag}_flow_arrows.mp4"), fps)

    stats_csv = os.path.join(out_dir, f"{tag}_flow_stats.csv")
    with open(stats_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frame_idx", "mean_magnitude", "std_magnitude", "mean_u", "mean_v", "max_magnitude"
        ])
        writer.writeheader()
        writer.writerows(stats_rows)

    mid = len(frames) // 2
    prev_frame = frames[mid]
    next_frame = frames[mid + 1] if mid + 1 < len(frames) else frames[mid - 1]

    validation_img = os.path.join(out_dir, f"{tag}_tracking_validation.png")
    validation_csv = os.path.join(out_dir, f"{tag}_tracking_validation.csv")
    validation_rows = validate_tracking(prev_frame, next_frame, validation_img, validation_csv, title_prefix=tag)

    summary_txt = os.path.join(out_dir, f"{tag}_summary.txt")
    with open(summary_txt, "w") as f:
        f.write(f"Video tag: {tag}\n")
        f.write(f"Source path: {video_path}\n")
        f.write(f"Segment start: {start_sec} sec\n")
        f.write(f"Segment duration: {duration_sec} sec\n")
        f.write(f"Frames processed: {len(frames)}\n")
        f.write(f"FPS used: {fps}\n\n")

        mean_mag_all = np.mean([r["mean_magnitude"] for r in stats_rows]) if stats_rows else 0.0
        mean_u_all = np.mean([r["mean_u"] for r in stats_rows]) if stats_rows else 0.0
        mean_v_all = np.mean([r["mean_v"] for r in stats_rows]) if stats_rows else 0.0

        f.write("Optical Flow Evidence\n")
        f.write("---------------------\n")
        f.write(f"Average motion magnitude across frames: {mean_mag_all:.4f}\n")
        f.write(f"Average horizontal flow (u): {mean_u_all:.4f}\n")
        f.write(f"Average vertical flow (v): {mean_v_all:.4f}\n\n")

        if validation_rows:
            avg_pred_err = np.mean([r["prediction_error_px"] for r in validation_rows])
            avg_before = np.mean([r["brightness_error_before"] for r in validation_rows])
            avg_after = np.mean([r["brightness_error_after"] for r in validation_rows])

            f.write("Tracking Validation Evidence\n")
            f.write("----------------------------\n")
            f.write(f"Average prediction error (pixels): {avg_pred_err:.4f}\n")
            f.write(f"Average brightness error before compensation: {avg_before:.4f}\n")
            f.write(f"Average brightness error after compensation: {avg_after:.4f}\n")
            if avg_after < avg_before:
                f.write("Brightness constancy is supported: compensated error is lower.\n")
            else:
                f.write("Brightness constancy support is weak for this pair (possible blur/occlusion/lighting change).\n")

    return {
        "stats_csv": stats_csv,
        "validation_csv": validation_csv,
        "validation_img": validation_img,
        "summary_txt": summary_txt
    }


def write_report_template(out_dir):
    content = r"""
# Optical Flow and Tracking Assignment Report

## 1. Objective
The objective of this assignment is to analyze motion in two captured videos using optical flow,
visualize the motion, interpret the optical flow information, derive motion tracking equations from
fundamentals, describe bilinear interpolation, and validate theoretical tracking with actual pixel locations.

## 2. Videos Used
- Video 1: [Describe your first captured video]
- Video 2: [Describe your second captured video]

For each video, a 30-second segment containing visible motion was selected.

## 3. Optical Flow Theory

### 3.1 Brightness Constancy
Let the image intensity at location $(x,y)$ and time $t$ be $I(x,y,t)$.
Assume that a moving point preserves brightness over a short time interval:

$$
I(x,y,t) = I(x+u, y+v, t+1)
$$

Using first-order Taylor expansion:

$$
I(x+u,y+v,t+1) \approx I(x,y,t) + I_x u + I_y v + I_t
$$

Substituting gives the optical flow constraint equation:

$$
I_x u + I_y v + I_t = 0
$$

where:
- $I_x$ = image gradient in the x-direction
- $I_y$ = image gradient in the y-direction
- $I_t$ = temporal intensity derivative
- $(u,v)$ = pixel displacement

### 3.2 Lucas-Kanade Tracking for Two Frames
For a small window, assume all pixels move with the same displacement $(u,v)$.
For each pixel $i$ in the window:

$$
I_{x,i}u + I_{y,i}v = -I_{t,i}
$$

Stacking for all pixels in the window:

$$
A d = b
$$

with

$$
A =
\begin{bmatrix}
I_{x,1} & I_{y,1} \\
I_{x,2} & I_{y,2} \\
\vdots & \vdots \\
I_{x,n} & I_{y,n}
\end{bmatrix},
\quad
d =
\begin{bmatrix}
u \\ v
\end{bmatrix},
\quad
b = -
\begin{bmatrix}
I_{t,1} \\ I_{t,2} \\ \vdots \\ I_{t,n}
\end{bmatrix}
$$

Least-squares solution:

$$
d = (A^T A)^{-1} A^T b
$$

This is the motion tracking equation used for two image frames.

### 3.3 Bilinear Interpolation
When tracked points move to subpixel coordinates, intensity must be estimated using interpolation.
For a point $(x,y)$ between integer pixel locations:

- $x_0 = \lfloor x \rfloor$, $x_1 = x_0 + 1$
- $y_0 = \lfloor y \rfloor$, $y_1 = y_0 + 1$
- $\alpha = x - x_0$
- $\beta = y - y_0$

Then:

$$
I(x,y) =
(1-\alpha)(1-\beta)I(x_0,y_0)
+ \alpha(1-\beta)I(x_1,y_0)
+ (1-\alpha)\beta I(x_0,y_1)
+ \alpha\beta I(x_1,y_1)
$$

Bilinear interpolation is necessary because motion estimates are generally not restricted to integer pixel positions.

## 4. Optical Flow Visualization and Interpretation

### 4.1 Video 1
Insert:
- flow HSV video observations
- flow arrow visualization observations
- numerical evidence from `video1_flow_stats.csv`

Possible inferences:
- dominant motion direction
- speed variation from magnitude
- whether motion is global (camera) or local (object)
- regions with stronger motion

### 4.2 Video 2
Insert:
- flow HSV video observations
- flow arrow visualization observations
- numerical evidence from `video2_flow_stats.csv`

Possible inferences:
- dominant motion direction
- speed variation from magnitude
- whether motion is global (camera) or local (object)
- regions with stronger motion

## 5. Evidence from Optical Flow
Use the generated summary/statistics files and mention:
- average magnitude
- average horizontal flow
- average vertical flow
- differences between the two videos

## 6. Tracking Validation Using Two Consecutive Frames

### 6.1 Video 1
Use:
- `video1_tracking_validation.png`
- `video1_tracking_validation.csv`

Discuss:
- predicted point locations from theory
- actual tracked points
- average prediction error in pixels
- brightness error before and after compensation

### 6.2 Video 2
Use:
- `video2_tracking_validation.png`
- `video2_tracking_validation.csv`

Discuss:
- predicted point locations from theory
- actual tracked points
- average prediction error in pixels
- brightness error before and after compensation

## 7. Conclusion
Summarize:
- what optical flow reveals about motion
- how the derived equations support tracking
- why bilinear interpolation is important
- how well theory matched actual tracked pixel locations
"""
    with open(os.path.join(out_dir, "assignment_report_template.md"), "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def main():
    parser = argparse.ArgumentParser(description="Optical Flow and Motion Tracking Assignment")
    parser.add_argument("--video1", type=str, required=True, help="Path to first video")
    parser.add_argument("--video2", type=str, required=True, help="Path to second video")
    parser.add_argument("--start1", type=float, default=0.0, help="Start time for first 30-second sample")
    parser.add_argument("--start2", type=float, default=0.0, help="Start time for second 30-second sample")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration of sample in seconds")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")

    args = parser.parse_args()

    ensure_dir(args.output)

    process_video(args.video1, args.start1, args.duration, args.output, tag="video1")
    process_video(args.video2, args.start2, args.duration, args.output, tag="video2")
    write_report_template(args.output)

    print("[DONE] Processing complete.")
    print(f"[DONE] Outputs saved in: {args.output}")


if __name__ == "__main__":
    main()