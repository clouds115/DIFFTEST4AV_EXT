# DIFFTEST4AV+ — Conversational Speaker Notes (14-Slide Talk)

**Target Length:** ~12–15 minutes + Q&A  
**Main LaTeX File:** [`main.tex`](main.tex) (14 numbered slides + 2 unnumbered backup slides at the end)

---

## Slide-by-Slide Talking Points (Natural Spoken Tone)

### Slide 1 — Title
- "Hi Dr. Elbaum, thanks again for making time to meet. Today I'll walk through **DIFFTEST4AV+**, the prototype extension I built on top of `DIFFTEST4AV` covering trajectory-based severity and camera frame warping."

### Slide 2 — Overview
- "To summarize what I put together:
  1. First, I matched the raw `comma2k19` CAN bus logs—vehicle speed and human steering—back to all 2,035 cached videos in the repo (about 1.82 million frames).
  2. In **Phase 1**, I replaced raw steering wheel angles in degrees with a kinematic bicycle model that measures lateral drift in **meters**, both as a 1-second constant lookahead (`horizon`) and a 15-frame rolling rollout (`window`). Across `OpenPilot_2k19`, that cut flagged SUT outlier frames by **40.4%** by removing stopped-car disagreements and single-frame twitches.
  3. In **Phase 2**, as the first step toward closed-loop testing, I built an Inverse Perspective Mapping (IPM) camera warper that shifts future road frames along each version's trajectory. Even before wiring OpenPilot back into the loop, comparing those warped views against the human driver's trajectory lets us tell apart **real SUT regressions** from cases where the **older versions failed**."

### Slide 3 — Starting Point: Open-Loop `DIFFTEST4AV`
- *(Keep this brief—30 seconds—since it's his paper!)*
- "Just to anchor notation: the baseline setup replays 15-FPS driving videos into 5 OpenPilot versions (`2022_04` up to the SUT `2023_06`), compares their steering wheel angle predictions in degrees at each frame, and filters candidate failures across three gates: **Confidence** via Dixon's Q-test, **Severity** via the angular gap to the nearest neighbor, and **Duration** across consecutive frames."

### Slide 4 — Motivation: Where Steering Angles Alone Can Mislead
- "While exploring the cached outputs, three practical edge cases stood out:
  1. **Speed is ignored:** A 15-degree disagreement while stopped at a traffic light produces zero physical movement, yet gets flagged; meanwhile, a smaller angle gap at 85 km/h on the highway causes meters of lane drift.
  2. **No vehicle inertia:** Scoring frames independently means a 1-frame, quarter-degree twitch when the other four versions output zero pushes Dixon's $Q$ close to 1 (>90% confidence), even though a physical car barely moves in 67 milliseconds.
  3. **4-vs-1 ambiguity:** Because all five versions watch the same human-driven recording, whenever `2023_06` disagrees with the four older versions, majority voting blames `2023_06`—even if `2023_06` actually fixed a perception miss that the older four shared."

### Slide 5 — Aligning `comma2k19` Telemetry & Prototype Modules
- "To bring vehicle speed into `OpenPilot_2k19`, I first had to match the 2,035 anonymized `.pkl` cache files back to raw `comma2k19` segments on HuggingFace.
- Instead of downloading 100 GB of raw ZIP chunks, `telemetry_loader.py` recovers the chunk ordering, streams just the CAN byte ranges over HTTP Range requests, resamples 20-FPS CAN speed and human steering onto the 15-FPS video timeline, and verifies every match via steering MAE.
- For the non-CAN YouTube/2016 datasets, `DataLoader` falls back to a constant 50 km/h speed. And notably, `OutlierDetection.py` didn't need any changes because Dixon's $Q$ ratio is scale-invariant—we simply pass meters instead of degrees."

### Slide 6 — Phase 1 Model: Kinematic Bicycle Rollout (`trajectory.py`)
- "For the physical model, I convert steering wheel angle to front tire angle using the Civic/ILX steering ratio ($15:1$) and $2.70\text{ m}$ wheelbase, and support two modes:
  - **Mode 1 (`horizon`):** Holds current speed and steering constant for 1 second along a circular arc. Whenever speed is zero, displacement is identically zero.
  - **Mode 2 (`window`):** Integrates $(x, y, \psi)$ forward across the next 15 frames (1 second) using the actual sequence of steering predictions and speeds, using terminal lateral position $y_W$ so single-frame spikes cancel out."

### Slide 7 — Phase 1 Results on `OpenPilot_2k19` (1.825M Frames)
- *(Reminder: Make sure you uploaded the two fixed `heatmap_2k19_horizon.pdf` and `heatmap_2k19_window.pdf` files into Overleaf `figures/` so the middle/right plots aren't squished!)*
- "Running all 1.825 million frames of `OpenPilot_2k19`:
  - The angle baseline flags **128,105** potential SUT outlier frames (7.02%).
  - **Mode 1 (`horizon`)** drops that by **33.9%** to **84,733** frames—eliminating 43,372 stopped-car frames.
  - **Mode 2 (`window`)** drops it to **76,324** frames (**-40.4%** total), removing another 8,409 transient micro-jitter frames."

### Slide 8 — Phase 1 Example: Stopped at a Red Light (`video_0284_15`, Frame 267)
- "Here's what that looks like visually—original steering arrows on the left, our 3D road projection and Bird's-Eye View inset on the right.
- At Frame 267 of `video_0284_15`, the car is completely stopped at a red light ($v = 0$). The angle baseline flags an $11.1^\circ$ gap at 83% confidence. Both trajectory modes output $0.00\text{ m}$. In this single 1-minute clip, that cuts flagged SUT frames from 694 down to 60."

### Slide 9 — Phase 1 Example: Single-Frame Highway Jitter (`video_0869_15`, Frame 222)
- "Here on a straight highway at 93 km/h, `AV1` through `AV4` predict $0^\circ$ while `2023_06` twitches by $0.27^\circ$ for one frame—giving 91.3% confidence in degrees. Mode 1 bounds it to 2.3 cm, and Mode 2's 15-frame rollout filters it out completely."

### Slide 10 — Phase 1 Example: Speed Scaling (Urban Turn vs. Highway Curve)
- "Conversely, trajectory severity amplifies high-speed disagreements. Comparing an urban turn at 33 km/h (left) against a highway curve at 83 km/h (right): in degrees, the highway gap actually looks *smaller* ($25.7^\circ$ vs. $29.9^\circ$). Because lateral drift scales with $v^2$, the highway case produces **1.66 m to 2.88 m** of lateral drift—2.4 to 5.4 times larger than the urban turn."

### Slide 11 — Phase 2: Trajectory-Based Camera Frame Warping (`frame_warper.py`)
- "Moving to Phase 2: to prepare shifted camera inputs for closed-loop testing—and to resolve 4-vs-1 disagreements—I also roll out the human driver's CAN steering over the same 15-frame window.
- Because the recorded future frame $I_{t+k}$ sits on the human path, $(\Delta y_k, \Delta\psi_k)$ tells us how far version $i$ drifted laterally and in heading from the camera recording.
- `frame_warper.py` remaps the image using a horizontal yaw shift plus ground-plane IPM below the road horizon, while alpha-blending the car's hood at the bottom so the dashboard stays fixed."

### Slide 12 — Phase 2 Case 1: Confirmed SUT Regression (`video_0284_15`, $190 \to 205$)
- "Looking at those two curve examples 1 second later ($k = 15$):
- On the urban street (`video_0284_15`), the 4-version consensus (middle) stays right with the human camera ($\Delta y = -2\text{ cm}$), while `2023_06` (right) drifts **0.70 m left and $10.8^\circ$** across the dashed line toward the oncoming red car. So here, `2023_06` genuinely regressed."

### Slide 13 — Phase 2 Case 2: Majority Failure Where SUT Improved (`video_0320_15`, $404 \to 419$)
- "Now look at the nighttime highway curve (`video_0320_15`) at 82 km/h, where the human steered $+21^\circ$ to $+24^\circ$ left around the bend.
- The four older versions (`AV1`–`AV4`, middle) failed to pick up the dark curve, drove nearly straight, and drifted **2.36 m right** completely off the lane.
- Meanwhile, `2023_06` (right) steered into the curve and stayed within **0.27 m** of the human driver inside the lane. Open-loop 4-vs-1 voting flagged `2023_06` as a failure here, when in reality `2023_06` fixed a nighttime curve miss."

### Slide 14 — Current Limitations & Next Steps
- "To be completely transparent about where the prototype stands today and its limitations:
  - First, OpenPilot itself is not inside the loop yet—the warped frames are rendered post-hoc from the cached steering predictions rather than fed back into `supercombo.onnx` step-by-step.
  - Second, planar IPM warps flat pavement accurately, though 3D objects above the road plane (like nearby cars) stretch when lateral drift gets very large ($>1.5\text{ m}$), and non-CAN datasets still use a fixed 50 km/h fallback.
  - So the natural next steps are: (1) feeding each warped frame $I'_{t+k}$ back into the OpenPilot runner at step $t+k$ to see whether a drifting model self-corrects or cascades, and (2) running the human-reference offset check across all flagged `comma2k19` clips to automatically separate regressions from bug fixes at dataset scale."

---

## Backup Slides (If Asked in Q&A)
- **Backup 1 (Table 6 Multi-Frame Durations):** Ready if he asks how `multi_frame.py` / Table 6 from the paper changes under metric thresholds (`0.1m`–`1.0m`).
- **Backup 2 (Warper Sanity Checks):** Shows zero-warp identity on the stopped car (`Frame 267 -> 282`) and 1.2 cm stability on highway micro-jitter (`Frame 222 -> 237`).
