Four vertical bars grow together on navy, crisp labels and values. Baseline y=400, 3 pixels per unit, width 96, centers x=160,336,512,688.

## Scene & Layout

Place the heading at (84,48), labels at y=430 and target values 23 px above each top. The camera and lighting are fixed. Use the CSV row order on a fixed navy canvas.

## Temporal Dynamics (81 frames @ 16 fps)

At frame 0 show the values above a common baseline. Height is round(3 * value * min(1,1.4*f/80)). Hold from 58 to 80.

## Invariance & Failure Modes

Keep baseline y=400, 96 px widths, unselected columns fixed. Fail on a swapped label, moving baseline or delayed column.
