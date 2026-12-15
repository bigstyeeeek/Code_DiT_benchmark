Show a sphere bouncing once on each of four descending steps from left to right in cool studio light. Lock the oblique orthographic camera to the reference view, with no text.

## Scene & Layout

Align four equally spaced treads with sharp drops. The ball starts above the first and advances horizontally. Use a fixed orthographic view, with height along world Y and motion in the plane z=0. No lettering.

## Temporal Dynamics (81 frames @ 16 fps)

Begin in free fall. Strike successive treads near frames 14, 33, 52 and 71. End above the last step after its rebound. Sample the baseline at t=f/16 seconds. Recompute event times for a changed initial state.

## Invariance & Failure Modes

Keep camera pose and scale, body identities, four horizontal treads, vertical risers, one contact per tread. Reject skipped steps, riser collisions or passage through a tread.
