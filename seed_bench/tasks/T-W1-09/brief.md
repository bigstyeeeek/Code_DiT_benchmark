Rotate three nodes at different speeds around a common center on navy with live angle readings and status badges. Use flat lighting, a locked camera and only the specified chart text.

## Scene & Layout

Place an ID and integer angle in degrees for each orbit inside the inner ring. Place three colored status badges in a left column. Start angles run clockwise from twelve. Use the CSV row order on a fixed navy canvas.

## Temporal Dynamics (81 frames @ 16 fps)

Advance each angle by omega_deg_s*f/16 modulo 360. At 40 check 2.5 seconds of travel. Continue through 80 without a reset at wraparound.

## Invariance & Failure Modes

Keep three fixed radii, badge positions, unselected speeds. Flag node jumps, angle sign errors or disappearing badges.
