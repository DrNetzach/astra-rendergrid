# Astra RenderGrid

[简体中文](README.md) | **English**

**A lightweight, resumable Blender GPU rendering toolkit for independent workstations.**

Astra RenderGrid turns an existing Blender scene into a set of independently renderable frames. It answers practical production questions: Is a second render process actually faster on this GPU? Which frames survived an interrupted job? Are the frames returned by different machines from the same scene and render configuration?

It is an orchestration tool, not a new ray-tracing engine, scene generator, cloud rental service, or automatic frame interpolator.

## Features

- **Explicit Cycles backends:** NVIDIA OptiX, CUDA, or explicitly selected CPU; unavailable GPU backends fail rather than silently falling back to CPU.
- **Measured concurrency:** compare real end-to-end frame throughput at different worker counts.
- **Weighted offline dispatch:** split a timeline across machines according to measured relative FPS.
- **Native subframe evaluation:** render additional timeline samples in Blender when changing the output frame rate.
- **Resumable output:** validate and skip completed frames; redistribute only pending frames after an interruption.
- **Frame integrity checks:** verify scene and configuration fingerprints, frame IDs and timing, PNG dimensions and integrity, and SHA-256 receipts.
- **Verified assembly:** merge disjoint frame sets and encode a silent H.264 MP4 with FFmpeg, checking its frame count and rate using ffprobe.
- **Agent-ready:** includes a reusable Skill for Codex and other compatible assistants.

## Requirements

- Python 3.10 or later; the CLI has no third-party Python runtime dependencies.
- Blender with Cycles (target: **Blender 4.5 LTS**).
- For OptiX/CUDA, a compatible NVIDIA GPU and driver.
- FFmpeg with `libx264` and the corresponding `ffprobe` for final video encoding and verification.

Run directly from the source checkout without installing Python packages. If Blender or FFmpeg is not on your PATH, pass `--blender "path/to/blender"` to probe, benchmark or render, and `--ffmpeg "path/to/ffmpeg"` to join.

## Quick start

From the repository root:

```shell
blender --background --factory-startup --python-exit-code 1 -P examples/make_demo.py -- run/meridian.blend
python -m rendergrid probe
python -m rendergrid plan run/meridian.blend run/master.json --output run/frames --start 1 --end 12 --source-fps 24 --target-fps 24 --width 640 --height 360 --samples 16 --backend OPTIX
python -m rendergrid render run/master.json --devices 0
python -m rendergrid verify run/master.json
python -m rendergrid join run/master.json --video run/meridian.mp4
```

This produces a half-second, 12-frame preview of the included original procedural brass armillary sphere. The full demo runs from source frames 1–96, or four seconds at 24 FPS. No downloaded models, textures, HDRIs, fonts, or cloud credentials are required.

If a compatible GPU is unavailable, create a **new plan** with `--backend CPU` and omit `--devices 0` from the render command. A successful CPU render does not establish OptiX support. H.264 with the yuv420p pixel format requires even output dimensions.

The installable console command is `astra-rendergrid`, equivalent to `python -m rendergrid`.

## Benchmark before increasing concurrency

```shell
python -m rendergrid benchmark run/master.json --devices 0 --concurrencies 1,2 --frames 6
```

Each trial renders the same selected timeline samples into an empty temporary directory. Compare successful frames per second (or wall-clock seconds per completed frame), not VRAM occupancy. Use `--workers-per-device 2` only if it actually improves throughput.

For two physical GPUs, first inspect their indices using `probe` for the selected backend, then try `--devices 0,1` with one worker per device as the starting point. Drivers, scene complexity, shader compilation, memory pressure, and I/O can change the optimum.

Historical observations from the production project that inspired RenderGrid:

| GPU / configuration | Seconds per completed frame |
| --- | ---: |
| NVIDIA L4, one process | 29.85 |
| NVIDIA L4, two processes (aggregate throughput) | 30.44 |
| RTX 4090 48 GB, one process | 15.83 |
| RTX 5090, one process (production observation) | ~8.3 |
| RTX 5090, two processes (aggregate throughput) | ~4.54 |

The L4/4090 comparison used the same six 1080p frames at a 64-sample cap. The 5090 dual-process observation measured 39 completed frames in 177 seconds; it is not a controlled same-frame comparison or an individual frame's render latency. **These historical numbers are not performance results for this public release or its demo scene.** [Benchmark methodology (Chinese)](docs/benchmark.md)

## Distribute frames across machines

Create two disjoint node plans:

```shell
python -m rendergrid split run/master.json run/jobs --nodes 2
```

For a second machine with approximately twice the measured throughput, add `--weights 1,2`. For three nodes with relative throughput 1:2:4, use `--nodes 3 --weights 1,2,4`. Weights express relative FPS; if you measured seconds per frame, invert them first. Static weighted sharding does not guarantee simultaneous completion.

Transfer the **same .blend with packed external resources**, the same RenderGrid version, and the corresponding node JSON to each machine. On node B:

```shell
python -m rendergrid render node-002.json --scene ./meridian.blend --output ./node-b-frames --devices 0
```

On node A, render `node-001.json` into its own output directory. Return both the PNG files **and** their JSON receipts to the coordinating machine, then merge and encode:

```shell
python -m rendergrid join run/master.json returned/node-a-frames returned/node-b-frames --video run/final.mp4
```

After an interruption, rerun a render job against its original output directory. Valid frames are skipped. To produce a new set of jobs containing only pending frames from the master output, use `split --only-pending` with a new job directory. Isolate conflicting or corrupt returned files before re-merging; the tool does not silently overwrite verified output.

There is no mandatory shared filesystem, SSH key, cloud API, or persistent service. This is **offline dispatch**, not automatic remote transfer, preemption, live elastic provisioning, or a GPU rental manager.

Use identical Blender and render settings on all nodes; packed `.blend` content is checked. External caches, plugins, and unbundled assets are not independently fingerprinted. Run a visual comparison on representative frames before dispatching the full job. [Operations and recovery guide (Chinese)](docs/operations.md)

## Repository layout

- `rendergrid/gpu.py`, `rendergrid/worker.py`: device discovery, explicit Cycles selection, Blender frame execution.
- `rendergrid/scheduler.py`, `rendergrid/ledger.py`: timeline sampling, sharding, measured throughput, receipt validation, and video assembly.
- `examples/make_demo.py`: original procedural armillary sphere scene.
- `skills/astra-rendergrid/SKILL.md`: reusable workflow instructions for compatible AI assistants.
- `tests/`, `examples/offline_smoke.py`: regression tests and command-line smoke test.

## Development and validation

```shell
python -m unittest discover -s tests -p "test_*.py" -v
python examples/offline_smoke.py
```

GitHub Actions runs offline checks on Windows and Linux with Python 3.10 and 3.12. All four configurations passed for the initial release. A successful `probe` verifies device enumeration, not RT Core utilization or a hardware speedup.

A real end-to-end CPU smoke test ran on Linux with Blender 4.3.2: rendered three frames of the included demo, validated all receipts, reran the job with all three completed frames skipped, then encoded and verified an H.264 MP4 at 128×72, 24 FPS, three frames. The release has not yet been re-benchmarked on RTX GPUs. Test your own scene, devices and concurrency before committing to a production render.

## License

[MIT + No Capture (MITNC-1.1)](LICENSE), SPDX identifier `LicenseRef-MITNC-1.1`. This is a custom **source-available** license with specific exclusions, not standard MIT or an OSI-approved open-source license. “NC” here means No Capture, not NonCommercial. Earlier copies released under MITNC-1.0 retain their original licenses. The LICENSE file governs the exact permissions, excluded parties, and redistribution conditions.

Blender, Cycles, FFmpeg, NVIDIA drivers, OptiX and their trademarks belong to their respective rights holders. Astra RenderGrid does not distribute those components or implement NVIDIA’s ray-tracing hardware.
