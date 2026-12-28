# milang web demos

Demos and games of [milang](https://github.com/klarh/milang) programs on the web,
built on [milang-bits-web](https://github.com/klarh/milang-bits-web)'s
libraries (pinned in `deps.mi`). They live here so that milang-bits-web
keeps to its libraries. Pushing to `main` compiles the published ones
(`demos.txt`) and deploys them to GitHub Pages.

| Demo | Description |
|------|-------------|
| **[md](md/)** | Lennard-Jones disks: 1024 disks in a periodic box, stepped by WebGPU compute kernels and drawn live. Up and down arrows heat and cool them. |
| **[shapes](shapes/)** | Polygons of Lennard-Jones stuff: 100 to 2500 regular polygons, stars (points and extension) or rectangles (aspect ratio) whose areas attract (or only repel) as Lennard-Jones material does, an edge pair at a time; or, for comparison, the vertex-edge sum of DEM. NVT at a packing fraction or NPT at a pressure; coloured by orientation, speed, spin or bond order (|&psi;<sub>n</sub>| or its phase); from a panel of parameters, with a frames-a-second trace. |

Games, each a loom program (frames, keys and pointers come in as messages;
a frame's drawing goes out as an effect):

| Game | Description |
|------|-------------|
| **[Lantern](lantern/)** | (canvas) Find the way out of a dark maze before the lantern's oil runs dry; oil cans wait in dead ends. Arrow keys or WASD, or hold the pointer toward a way. |
| **[Ring flyer](flyer/)** | (scene) Glide down an endless valley through gold rings; three missed, or the ground, end the flight. Arrow keys or WASD, or hold the pointer. |

md and shapes need a browser with WebGPU; Ring flyer uses WebGPU or WebGL2.

## Building

You need milang (0.7.0 or newer) and [emscripten](https://emscripten.org)'s
`emcc` on `PATH`.

```bash
./build.sh               # the published demos, and an index, into site/
./build.sh shapes        # one demo, into site/shapes/
python3 -m http.server -d site   # then open http://localhost:8000
```

To try a demo against a local milang-bits-web checkout, point `deps.mi`'s
imports at it for the while (`scene = import "../milang-bits-web/scene/scene.mi"`).

To publish a demo, add a line for it to `demos.txt`.
