# UNTAMED

A 54-second wildlife trailer in the look of a late-1890s western game. No humans appear in it, and no
video-generation model was used: every shot is geometry, fur, light and fog computed by the scripts in `src/`.

Watch: [`untamed.mp4`](untamed.mp4) (1920x1080, 24 fps, 2.39:1 letterbox, stereo)

## How it is made

| Stage | Scripts | What happens |
|---|---|---|
| Animals | `parse.py`, `animals.py` | Low-poly public meshes are re-posed, given IK walk cycles and neck bends, and subdivided |
| Eagle | `feather.py` | Flight feathers, coverts, fanned tail and contour plumage modelled one by one over a deforming flight cage |
| Landscape plates | `dem.py`, `sat.py`, `plate.py`, `haze.py` | Real Teton elevation data, satellite ground colour, 1.3 million instanced conifers, physical haze |
| Shots | `wild.py`, `shots.py`, `render_all.sh` | Blender Cycles path tracing: hair-strand fur, grass, snow, water, motion blur, depth of field |
| Opening | `fg.py`, `dawn.py` | Parallax push-in with ray-marched valley mist |
| Finishing | `post.py`, `eaglefix.py` | Temporal denoise, frame interpolation, volumetric dust and fog, film tone curve, bloom, grain |
| Titles | `titles.py` | Cards, and a two-ink print made from a rendered frame |
| Sound | `music.py`, `master.sh` | Score and every effect (howl, bugle, growl, hooves, water) synthesised from scratch |
| Edit | `edl.py`, `assemble.py` | Cut on a 90 bpm grid, 16 frames per beat, and encoded with ffmpeg |

The scripts read a work folder from the `WS` environment variable (it holds `src/`, `work/` and `dl/`) and the
mesh repository checkout from `ROME`.
They need Python with `bpy`, `numpy`, `scipy`, `opencv-python-headless`, `OpenEXR`, `rasterio`, `pillow` and
`soundfile`, plus ffmpeg. A full render takes several hours on 4 CPU cores.

## Third-party material

- Animal base meshes: [dataarts/3-dreams-of-black](https://github.com/dataarts/3-dreams-of-black), Apache License 2.0. Modified.
- Elevation: USGS 3D Elevation Program (public domain).
- Ground colour: contains modified Copernicus Sentinel data (2023).
- Bark textures: [ez-tree](https://github.com/dgreenheck/ez-tree), MIT.
- Typefaces: Rye and IM Fell English SC, SIL Open Font License.

An original fan-style piece. It is not affiliated with any game publisher and uses no game assets, music or logos.
