Trace three labeled square waves across navy from left to right behind a single moving cursor. Use flat lighting, a locked camera and only the specified chart text.

## Scene & Layout

Align names at x=124 right justified. Each bit spans 62 px. High is 28 px above the channel center and low is 28 px below. Use the CSV row order on a fixed navy canvas.

## Temporal Dynamics (81 frames @ 16 fps)

Reveal one bit per eight frames with vertical edges at changes. The cursor reaches x=460 at frame 40 and x=770 at 80.

## Invariance & Failure Modes

Keep channel order, clock period, shared cursor. Reject sloped transitions or edges ahead of the cursor.
