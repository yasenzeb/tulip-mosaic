# tulip-mosaic

One seamless 36 s loop, rendered offline by Python (numpy + Pillow) and played as a silent autoplaying video: tulip bouquet -> cream/pink bouquet -> a heart made of "I love you" in many languages, with cell-level dissolves between them.

`show.py` renders the timeline (12 s per scene, all motion periodic so the last frame flows into the first), `bouquet.py` / `lily.py` / `heart.py` build the three scenes, `index.html` is the page.
