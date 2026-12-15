Count up four labeled production totals in a two by two navy grid with synchronized progress strips. Use flat lighting, a locked camera and only the specified chart text.

## Scene & Layout

Use row-major cards with 24 px padding. Set name, integer and strip center at offsets y=30, 79 and 130. Tint the tile with its row color at 15 percent over navy. Use the CSV row order on a fixed navy canvas.

## Temporal Dynamics (81 frames @ 16 fps)

Linearly increase each count from zero to its value over frames 0 to 80. At 40 show half totals. Strip fraction is unrounded count divided by capacity.

## Invariance & Failure Modes

Keep card bounds, fixed capacities, other counters. Reject independent strip drift or clipped digits.
