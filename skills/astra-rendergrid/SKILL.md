---
name: astra-rendergrid
description: Plan, benchmark, resume, merge and verify Blender Cycles frame sequences using the Astra RenderGrid CLI. Use for a local workstation or independently prepared render nodes.
---

Use an existing checkout containing `rendergrid/`; see `python -m rendergrid --help` for available switches.

1. Start with a trusted packed .blend. Record Blender/driver versions, image size, timeline FPS, samples and chosen backend. With `probe`, distinguish device enumeration from a successful render. Request OPTIX only if listed; don't silently substitute CUDA/CPU.
2. Create a master job under a new work directory with `plan`. Source start/end are inclusive input-frame intervals. Changing target FPS samples subframes rather than duplicating PNGs; simulation caches or baked motion may not interpolate.
3. Run `benchmark` before adding same-device workers. Compare aggregate seconds per completed frame on the same frame set. More occupied VRAM isn't a speed target. Keep one worker if two slow down or fail. If no real device is available, say what is unverified instead of extrapolating.
4. Run `render` locally or `split` into offline node plans. If measured node speeds differ, pass relative FPS via `split --nodes 3 --weights 1,2,4`; don't use VRAM or seconds per frame as weights. On another node use `render <node.json> --scene <same-packed.blend> --output <frames-dir>`. The tool neither rents machines nor distributes files. Do not start rented resources, spend credits or copy user files outside the authorized scope.
5. `verify`, then `join` returned frame directories against the master plan. Do not blindly overwrite conflicts, certify incomplete output, or delete the source images before the owner accepts the movie. A joined MP4 is silent; audio mixing is separate.
