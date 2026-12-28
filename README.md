# milang web demos

Demos of [milang](https://github.com/klarh/milang) programs on the web,
built on [milang-bits-web](https://github.com/klarh/milang-bits-web)'s
libraries (pinned in `deps.mi`). They live here so that milang-bits-web
keeps to its libraries. Pushing to `main` compiles the published ones
(`demos.txt`) and deploys them to GitHub Pages.

| Demo | Description |
|------|-------------|
| **[md](md/)** | Lennard-Jones disks: 1024 disks in a periodic box, stepped by WebGPU compute kernels and drawn live. Up and down arrows heat and cool them. |
| **[shapes](shapes/)** | Polygons of Lennard-Jones stuff: triangles, squares, hexagons, rods, L shapes and chevrons whose areas attract (or only repel) as Lennard-Jones material does, an edge pair at a time; or, for comparison, the vertex-edge sum of DEM. *Not published yet:* it needs milang-bits' shader fix in a release of milang-bits-web. |

The GPU demos need a browser with WebGPU.

## Building

You need milang (0.6.4 or newer) and [emscripten](https://emscripten.org)'s
`emcc` on `PATH`.

```bash
./build.sh               # the published demos, and an index, into site/
./build.sh shapes        # one demo, into site/shapes/
python3 -m http.server -d site   # then open http://localhost:8000
```

To try a demo against a local milang-bits-web checkout, point `deps.mi`'s
imports at it for the while (`scene = import "../milang-bits-web/scene/scene.mi"`).

To publish a demo, add a line for it to `demos.txt`.
