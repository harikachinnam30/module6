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
