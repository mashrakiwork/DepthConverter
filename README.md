<div align="center">

<img src="docs/media/logo.png" alt="DepthConverter" width="120">

# DepthConverter

### Turn your 2D images and videos into 3D for your VR headset.

**Runs entirely on your own PC. Nothing is uploaded anywhere.**

![Local and offline](https://img.shields.io/badge/runs-100%25%20local-2ea44f?style=for-the-badge)
![Full and half SBS](https://img.shields.io/badge/output-full%20%26%20half%20SBS-7c5cff?style=for-the-badge)
![NVENC](https://img.shields.io/badge/encoding-NVENC%20%C2%B7%20x265-e5484d?style=for-the-badge)
![License](https://img.shields.io/badge/license-all%20rights%20reserved-555?style=for-the-badge)

[**See it in action**](#see-it-in-action) &nbsp;·&nbsp; [**What you get**](#what-you-get) &nbsp;·&nbsp; [**Quick start**](#quick-start-new-pc) &nbsp;·&nbsp; [**Project layout**](#project-layout)

</div>

<br>

https://github.com/user-attachments/assets/1b1b1ad2-1cd0-4e5f-9199-d7ebd44cdc68

<sub align="center">Real capture of the real app doing real work on the GPU. The middle of each job is time-lapsed, and the clip says how much real time was cut.</sub>

<br>

## Why DepthConverter

Most of what you own was never filmed in 3D. DepthConverter estimates how far away every pixel is, then builds a separate view for each eye, so your photos, manga and videos gain real depth in a headset. One app covers the whole job, and **one Start button can run all of it**.

|  |  |
|---|---|
| 🔒 **Stays on your machine** | Everything runs locally with telemetry off. The only network traffic is the one-time download of the model you pick. |
| 🔍 **Sharper input, better 3D** | AI upscaling to 2x, 3x or 4x before depth and stereo, in overlapping GPU tiles so even 4K fits in limited VRAM. |
| 🧠 **Your pick of depth models** | Depth Anything V3 and V2 and MiDaS/DPT presets, or paste any HuggingFace depth model. |
| 🥽 **Made for the headset** | Output is tagged so players detect the 3D layout on their own, and the per-eye aspect ratio always matches the source. |

<br>

## See it in action

### 1 · Upscale (optional)

Upscale images or a whole video with Real-ESRGAN-family models. Doing this *before* depth and stereo gives the best 3D. If your GPU runs out of memory, the tile size halves itself instead of the job crashing.

https://github.com/user-attachments/assets/59fff82e-f240-48bf-8acd-57eabd19ee5d

<br>

### 2 · Estimate depth

Pick a video, an image or a folder of images. A depth model runs on your GPU and produces a depth map for every frame, with smoothing so the depth doesn't flicker.

https://github.com/user-attachments/assets/be61aa6c-f78b-40c7-bce8-f15d79655918

<br>

### 3 · Convert to side-by-side 3D

Each frame is warped pixel by pixel on the GPU into a left and right eye pair, encoded as full or half SBS. Audio is carried over from the original.

https://github.com/user-attachments/assets/8cb9a5b0-9c33-488e-b80c-e367acc2d219

<br>

## What comes out

Taken straight from the files the app wrote: the original, the estimated depth, and the two halves of the full-SBS frame. The eye views look almost identical because they nearly are. Each is the same frame shifted by an amount that grows with how near each pixel is, and that difference is the whole of the 3D.

https://github.com/user-attachments/assets/51cb0320-259e-43d7-b14e-0551bd435f8e

<br>

## What you get

<table>
<tr>
<td width="50%" valign="top">

**🎬 Images and video**
- Single video, single image or a whole folder
- Natural image order, so books and manga stay in reading order
- Optional slideshow video from an image folder
- Constant RAM use, however long the video is

</td>
<td width="50%" valign="top">

**🥽 Comfortable 3D**
- Adjustable 3D strength
- **Auto convergence** keeps the subject on the screen plane
- Anti-aliased object outlines and smoothed depth edges
- Black bars removed automatically, so they never eat VR resolution

</td>
</tr>
<tr>
<td width="50%" valign="top">

**⚡ GPU first**
- FP16 inference with a batch size chosen from your free VRAM
- Halves itself on out-of-memory instead of crashing
- NVENC GPU encoding on NVIDIA cards, plus x265 and x264

</td>
<td width="50%" valign="top">

**🖱️ Simple to run**
- Three tabs, or **Run all** with one input and one output folder
- First run sets everything up by itself, FFmpeg included
- Every choice is saved and restored on the next launch

</td>
</tr>
</table>

<br>

## Requirements

- **Windows** is the main platform, and Linux and macOS launchers are included.
- A **CUDA-capable NVIDIA GPU** is what it's built for. NVENC encoding needs one too.
- A VR headset and a player such as Skybox to watch the result.

<br>

## Quick start (new PC)

**Windows**: double-click **`DepthConverter.bat`**. It hands the app to
`pythonw.exe` and exits, so **no console window stays open** — only a brief
flash while the batch file itself runs, which is a Windows limitation of any
`.bat`. The first run shows a console on purpose, so you can watch the setup
downloads, and it creates **`DepthConverter.lnk`** — use or pin that shortcut
to launch with the app icon and no flash at all.
**Linux / macOS**: run **`./depthconverter.sh`**.

On first run the launcher sets up everything automatically:
[uv](https://docs.astral.sh/uv/), a managed Python 3.12, all dependencies —
including CUDA-enabled PyTorch — and a **full FFmpeg build (x265 + NVENC)**
into `tools/ffmpeg`. Later runs start the app instantly, with no console
window on Windows.

You can also run the setup and app manually:

```powershell
.\setup.ps1            # or ./setup.sh on Linux/macOS
uv run depthconverter
```

### ffmpeg

Setup installs a full FFmpeg into `tools/ffmpeg` (Windows and Linux x86_64),
which the app prefers automatically — this enables **NVENC GPU encoding**
(`hevc_nvenc` / `h264_nvenc`) on NVIDIA cards. If it's missing, the app falls
back to an ffmpeg on PATH, then to the basic bundled `imageio-ffmpeg` binary.
The encoder dropdown only ever lists what your ffmpeg actually supports.

## Usage tips

- **Models**: presets include Depth Anything **V3** (DA3 Small/Base/Large and
  Mono-Large — Mono-Large is tuned for monocular depth, ideal for 2D→3D),
  Depth Anything V2, and MiDaS/DPT. The dropdown is editable — paste any
  HuggingFace depth-estimation repo id. Models download once and are cached
  locally.
- **Depth convention**: *white = near, black = far*. Only use the invert
  checkbox if your depth output visibly shows the opposite (or 3D looks
  "inside out" in VR).
- **Input**: the Depth tab accepts a single video file, a single image file,
  or a folder of images.
- **Image order**: image folders are processed in natural numeric order
  (`1 → 2 → … → 11`, also `00/01` styles and `page_2` before `page_11`), so
  book/manga slideshows always come out in reading order.
- **3D strength (disparity)**: this is the *total* disparity budget between
  the eyes as % of width. 1–1.5 % is comfortable; more pops harder but risks
  eye strain and double vision. **Auto convergence** (default) tracks the
  subject depth so the main subject stays on the screen plane — keep it on
  unless you have a reason not to.
- **Black borders**: the Upscale and Converter tabs remove constant black bars
  (letterbox/pillarbox) by default, so bars are never upscaled and never eat
  VR resolution. Videos are sampled across their whole duration, so dark
  scenes or fade-ins don't cause overcropping. Untick the checkbox to keep
  the bars.
- Every job logs the completion time per output (HH:MM:SS).
- All folder/file choices and options are saved automatically
  (`~/.depthconverter/config.json`) and restored on the next launch.

## VR playback (important)

Output files are tagged so players auto-detect the 3D layout:

- Full SBS (2× width): `name_Full_SBS_LRF.mp4`
- Half SBS (same width): `name_Half_SBS_LR.mp4`

If a video looks **squeezed** (too wide / too short) or you see **double
images** in the headset, the player is interpreting a *full* SBS file as
*half* SBS. In Skybox open the format menu and select **Full SBS**
(or "3D → Side-by-side → full"). VLC on a monitor always shows the raw
double-wide frame — that is normal and correct for a full SBS file.

Note: Skybox **remembers the format you chose per file name**. If you
re-generate a video under a name you used before, it reapplies the old
(possibly wrong) setting — give new versions a fresh name, or delete the old
entry from Skybox's library/history first.

## Performance notes

- Frames stream through ffmpeg pipes — RAM use is constant regardless of video
  length; nothing is ever fully loaded into memory.
- Inference runs in FP16 with a batch size chosen from your free VRAM, and
  automatically halves on out-of-memory instead of crashing.
- Depth videos use temporally smoothed normalization to avoid depth flicker.
- Encoding streams directly into x265/x264 (or NVENC when available).

## Project layout

```
app/
  main.py            entry point (DPI-aware Qt app)
  config.py          persistent settings (JSON)
  core/
    hardware.py      CUDA detection, VRAM-based batch sizing
    models.py        model registry + HF download/cache
    depth_engine.py  batched FP16 inference, OOM backoff, normalization
    video_io.py      streaming ffmpeg reader/writer, encoder detection
    sbs.py           GPU stereo warping (DIBR)
    upscale.py       AI upscaling (spandrel models, tiled VRAM-safe inference)
    pipeline.py      the jobs (upscale, depth, SBS) + the run-all chain
  ui/                PySide6 tabs (Upscale, Depth, Converter, Run all)
tools/
  record_demo.py     scripts the real app and records the README's clips
```

## Regenerating the README animations

```powershell
uv run python tools/record_demo.py              # every act
uv run python tools/record_demo.py depth convert
```

It drives the shipping window, runs the real pipeline, and writes
`demo-*.mp4`, which are uploaded to GitHub and embedded in this README by URL
rather than committed. Recording uses a throwaway settings file, so it never
touches your own saved paths and options.

The demo clip ships in the repo at `assets/demo/source.mp4`, committed rather
than fetched so a recording is reproducible offline and survives the source
going away. It came from
[Pexels](https://www.pexels.com/video/beautiful-woman-looking-at-camera-8496259/)
under the [Pexels License](https://www.pexels.com/license/), which allows
commercial use and requires no attribution.

## License

Source available, all rights reserved. See [LICENSE](LICENSE).
