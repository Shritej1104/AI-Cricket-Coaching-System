# Recording protocol for the next data session

What the current recordings cannot support, and how the next session fixes it.

Measured on the current recordings (Camera 1 = batter, Camera 2 = bowler's end):
* Shot recognition: the former CNN+LSTM model predicted "cover" for all 13 own clips. The pose models reach 10/13 in
  leave-one-clip-out, but all clips are one batter on one day, and recording format (30 fps 1080p vs 60 fps 4K) is
  correlated with the shot class. A genuinely unseen test set is needed before any deployment decision.
* Length / line: the Camera 2 pitch has no stumps and no crease markings, so no calibration landmarks exist.
* Camera sync: the clips were trimmed separately; audio cross-correlation gives offsets from -1.9 s to +1.7 s (no
  consistent value). The ball cannot be related to the batting timing.
* Camera 1 moves (hand-held); timing now compensates for it, but a fixed camera is more accurate.

## Do this next time
1. **Same format for every clip**: pick one setting (e.g. 1080p, 60 fps) on both phones and keep it for all shots.
2. **Tripods** for both cameras; do not move them between deliveries. Camera 1 at the bowler's end as now.
3. **Mark the pitch**: stumps at both ends and chalked popping creases (1.22 m in front of the stumps), or 4-6 cones at
   positions measured with a tape (write them down; see a calibration script with measured points).
4. **One clap per recording**, visible and audible to both cameras, before the delivery; start both recordings before
   the clap and do not trim the start (gives a per-clip sync offset).
5. **Balanced, mixed order**: at least 10 cover drives, 10 pulls, 10 square cuts, recorded in mixed order (not all covers
   first) so that light and time of day are not tied to a shot; ideally a second batter for 5 of each.
6. Name files by shot as now (cover*, pull*, squarecut*); keep originals untouched.

## Then
Run the batch analysis on the new Camera 1 folder; the generated `index.html` reports per-class accuracy on clips the model has never seen. That is the result to base any deployment decision on.
