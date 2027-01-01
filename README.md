# Diamond Sparkle · Octane Live

A Blender add-on for jewelry artists working with Octane and rendered PNG sequences. Adjust bloom in the viewport, preview colored flashes on a short sequence, then process the final frames.

> **Back up your renders first.** Frame baking replaces processed PNG files in the Blender output directory. Use an empty test folder and keep the originals elsewhere.

## Installation

1. Save your scene. Disable older Octane Live versions and restart Blender.
2. In the repository, open the Diamond Sparkle ZIP and download the raw file. Alternatively, ZIP the [add-on folder](diamond_sparkle_octane_live_v13/) with its folder name intact. The folder should contain the file `__init__.py` directly.
3. In Blender, open **Edit → Preferences → Add-ons → Install from Disk**, choose the add-on ZIP and enable it.
4. In the 3D Viewport, press **N** and open **Octane Sparkle 1.3**.

The intended environment is Blender 5.2 with Octane 2026.4. Compatibility with your specific build should be checked locally. The distributed archive is labeled 1.3.1 Preview Match Fix. The main module reports 1.3.0 and the panel displays 1.3. This community project is independent of OpenAI.

## First test

1. Set the animation range to frames 1–3 and choose PNG (RGB or RGBA) in a new output directory.
2. Use **CHECK OCTANE CONNECTION** before enabling the live look. Native bloom affects the whole image. Use **RESTORE PREVIOUS OCTANE SETTINGS** to revert the saved post-processing values.
3. Use the mini preview to judge the timing and colors of flashes. Stone selection relies on image features and may also pick up bright metal reflections.
4. Click **V1.3: RENDER + BAKE EVERY FRAME**. Wait for the worker to report completion, then inspect the PNGs on disk. Use **CHECK V1.3 BAKE STATUS** if processing appears stalled.

Colored flashes are applied to PNG pixels. They are separate from the native Octane viewport effect. A frame without a sufficiently bright highlight may receive no flash. The PNG workflow does not process EXR files.

[Українська інструкція](diamond_sparkle_octane_live_v13/README_UA.txt)

## Reporting issues

Include your Blender and Octane versions, operating system, PNG settings, and the steps that reproduce the problem. For a preview mismatch, include the same frame from the preview and final output if you can share it publicly.
