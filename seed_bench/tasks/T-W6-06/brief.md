Show a ball arcing over a central wall and bouncing on a broad landing pad in cool studio light. Lock the oblique orthographic camera to the reference view, with no text.

## Scene & Layout

Place the launch point left of a narrow upright obstacle. Extend the landing pad well to its right. Use a fixed orthographic view, with height along world Y and motion in the plane z=0. No lettering.

## Temporal Dynamics (81 frames @ 16 fps)

Launch at 0. Cross the wall near the apex at 16. Land near 33, then follow lower rebounds across the pad through 80. Sample the baseline at t=f/16 seconds. Recompute event times for a changed initial state.

## Invariance & Failure Modes

Keep camera pose and scale, body identities, wall and pad geometry, unobstructed flight, horizontal speed. Reject a wall intersection, an early bounce or an unexplained change of direction.
