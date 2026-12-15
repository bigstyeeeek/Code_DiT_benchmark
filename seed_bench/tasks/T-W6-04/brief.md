Show a ball falling to the right and rebounding three times from a horizontal floor in cool studio light. Lock the oblique orthographic camera to the reference view, with no text.

## Scene & Layout

Use a clear gap beneath the initial ball. The floor extends across the screen. Use a fixed orthographic view, with height along world Y and motion in the plane z=0. No lettering.

## Temporal Dynamics (81 frames @ 16 fps)

Drop at 0 with horizontal speed. Contacts near 20, 49 and 70 launch successively shorter arcs. End before a fourth impact. Sample the baseline at t=f/16 seconds. Recompute event times for a changed initial state.

## Invariance & Failure Modes

Keep camera pose and scale, body identities, constant horizontal speed, floor elevation, normal restitution 0.72. Reject equal-height bounces, tunneling or an extra impact.
