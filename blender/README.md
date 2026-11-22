# Blender Geometry Nodes gas-step integration

This directory contains a source overlay and installer for Blender commit
`377d577d520472f2702e456b26c17dffc663dc52`.

## Apply

From a clean Blender checkout at the pinned commit:

```sh
python3 /path/to/repository/blender/apply_integration.py /path/to/blender --check
python3 /path/to/repository/blender/apply_integration.py /path/to/blender
```

The installer verifies the checked-out commit and expected source anchors before writing. Use
`--allow-unpinned` only when intentionally porting the overlay to another revision.

It copies six source files (mirrored under `blender/intern` and `blender/source` for review),
copies the sparse solver's sources from this repository's `include`, `src` and `gpu` directories
into `intern/sparse_gas`, and edits five upstream files:

| Upstream file | Edit |
| --- | --- |
| `intern/CMakeLists.txt` | Adds `intern/sparse_gas` next to `intern/mantaflow` (both with `WITH_MOD_FLUID`). |
| `intern/mantaflow/CMakeLists.txt` | Adds the engine sources and defines `TBB=1` for the engine source, which includes Mantaflow's kernel headers. |
| `source/blender/nodes/geometry/CMakeLists.txt` | Adds the node source; with `WITH_MOD_FLUID` and `WITH_OPENVDB`, defines `WITH_FLUID` and links `bf_intern_mantaflow` and `bf_intern_sparse_gas`. |
| `source/blender/makesrna/intern/rna_nodes_geometry.cc` | Defines the node's RNA struct. Built-in node registration asserts without it. |
| `scripts/startup/bl_ui/node_add_menu_geometry.py` | Adds the node to Add > Simulation. |

Build Blender with `WITH_MOD_FLUID=ON` and `WITH_OPENVDB=ON`. The node type is registered in every
configuration; without Mantaflow or OpenVDB it reports an error and passes its input through.

The sparse solver's GPU kernels are compiled when CMake finds the Vulkan headers (Blender's own
`lib/<platform>/vulkan`, or the Vulkan SDK) and `glslangValidator` (the Vulkan SDK; set
`VULKAN_SDK` or put it on `PATH`). Configure prints `Sparse gas solver: Vulkan kernels enabled`
when it found both. Blender links no Vulkan library for them: the loader (`vulkan-1.dll`,
`libvulkan.so.1`) is opened when the node first needs a device.

## Pyro Simulation modifier

`blender/assets/smoke_assets.py` builds the Pyro node-group assets and installs them into a
Blender build's own Essentials library (`datafiles/assets/nodes/pyro_simulation_assets.blend`,
plus two catalogs in `blender_assets.cats.txt`):

```sh
blender -b --factory-startup --python blender/assets/smoke_assets.py
```

The Windows build workflow runs it, so its zip already has them. It also puts
`smoke_assets.py` and `update_pyro_assets.bat` next to `blender.exe`: changes to the presets and
node groups need no new build, only a newer `smoke_assets.py` in that folder and a double-click
on `update_pyro_assets.bat` (with Blender closed). The workflow keeps compiled files between
runs with sccache, so a build after a C++ change recompiles only what changed.

Two modifiers, as Houdini splits sourcing from the solver:

**Add Modifier > Physics > Pyro Emitter** turns a mesh into *pyro points*: points with a radius
that emit density, temperature, fuel and expansion (1/s, the push of an explosion) and carry a
velocity. Its Preset menu: Explosion, Explosion Trails, Fireball, Ground Blast, Muzzle Flash,
Smoke Puff (bursts), Debris Trails (trails only), Smoke, Campfire, Candle (the mesh's volume),
Trail, Large Plume (particles), or Custom.

- **Burst** follows Houdini's Pyro Burst Source: random spikes (its "trailings") from a core at
  the mesh's centre. Each spike is a cone of points, `Thickness` (of the burst's radius) at its
  base and `Tip Thickness` of that at its tip. `Spikes`; `Roundness` (the shortest spike
  relative to the longest: 1 a ball, 0 ragged); `Long Spikes` (above 1 most spikes are short
  and a few long); `Spike Length` (how far in from the tip a spike reaches); `Thickness
  Variation`; `Spike Bend` (spikes curve sideways toward their tips); `Spike Fill` (points
  per spacing); `Core Size` and `Core Strength` (a solid ball at the centre, and how strongly
  it and the spikes' bases emit); `Shape Noise` (lumpy outline); `Direction` and `Spread` (a
  cone: 180 all round, 80 a ground blast with a half-ball core, 15 a muzzle flash); `Size`,
  `Outward Expansion` and `Expansion Curve` (how much it grows, fast at first); `Start Frame`,
  `Duration` (frames) and `Fade`; and several `Bursts` a few frames apart and a little
  scattered. Its points move outward at the burst's own expansion speed (`Outward Speed`)
  plus `Speed Noise`.
- **Trails** follow Houdini's Pyro Trail Path and Trail Source: `Trails` pieces thrown out of
  the centre at `Trail Speed` (less by up to `Speed Variation`) within `Trail Spread` degrees
  of `Direction`, slowed by `Trail Drag` and pulled down by `Trail Gravity` (world gravity,
  however the emitter is turned), each flying for `Trail Life` frames (less by up to `Life
  Variation`), launched over `Launch Window` frames. The last `Trail Length` frames of each
  path emit, `Trail Size` at the head and tapering behind it, at `Trail Strength` of the
  amounts above, dying down by `Trail Fade`, drifting by `Trail Wobble`, and giving the gas
  `Trail Push` of their velocity. Trails add to any emit type; Emit Type **Trails** emits
  trails only. `Show Paths` draws each trail's whole flight as a line, to aim them.
- **Volume** and **Surface** fill the mesh or cover its surface with points `Point Spacing`
  apart; **Particles** runs a particle simulation off the surface that emits smoke (for
  sparks or debris themselves, use the Pyro Particles modifier below).
- **Velocity**: `Initial Velocity`, `Source` (share of the emitter's own motion), `Normal` and
  `Velocity`. Velocities are world-oriented.

**Add Modifier > Physics > Pyro Simulation** simulates pyro points: the object's own (put it
after a Pyro Emitter) and those of the objects in its `Emitters` collection. On a mesh with no
emitter at all it fills the mesh with plain smoke. Its Preset menu sets the look: Smoke, Fire,
Explosion, Large Plume, or Custom.

- **Fire**: fuel burns at `Burn Rate` into heat (`Flame Heat`) and smoke (`Flame Smoke`); flame
  fades at `Flame Cooling`; `Gas Release` makes burning gas expand, the push of a fireball.
- **Turbulence**: large swirls, fine swirls that act where the flow moves (after the large
  ones), and `Disturbance`, small fast noise in the thin smoke at the edges that breaks up
  smooth caps, as Houdini's disturbance does.
- **Domain**: voxel size, domain size, Emitters and Colliders collections. The domain is centred
  on the emitters on the first frame, its floor a tenth of its height below them.

- **Display**: `Smoke Density` (viewport and renders), `Viewport Density` (multiplies it in
  the viewport only) and `Flame Brightness` change only the look. Flames glow in Material
  Preview and Rendered view: the material colours the `flame` grid from dark red through
  orange to yellow, with a `glow` grid (flame × Flame Brightness) for its strength. Solid view
  draws only a volume's first grid, in its material's viewport colour, so the display keeps
  the shown density first, and `Flame In Solid View` adds the flame as a second, orange volume
  there (viewport only, and with no volume shader, so it never renders).

**Add Modifier > Physics > Pyro Particles** is a particle simulation of its own, for sparks,
embers and debris (presets Sparks, Embers, Debris, or Custom):

- **Emission**: `Rate` particles per second from `Start Frame` to `End Frame`, from the mesh's
  `Surface` or `Volume` (`Emit From`), or, with `From Pyro Points` and the modifier after a
  Pyro Emitter, from random Pyro Emitter points inside their puffs, as the Pyro Simulation
  gathers them. Each lives `Lifetime` seconds (less by up to `Lifetime Variation`); `Seed`.
- **Velocity**: `Inherit Velocity` × the source's velocity (each vertex's world motion since
  the previous step, or the pyro points' `velocity`; the object's motion where they carry
  none), plus `Normal Speed` out of the surface, random `Spread` and a `Velocity` vector. New
  particles start at a random moment within the step, so a moving emitter leaves no gaps.
- **Forces**, stepped in a Simulation Zone in world space: `Gravity` (a vector), `Drag`,
  `Turbulence` (4D noise of `Turbulence Scale` changing at `Turbulence Speed`) and `Follow
  Smoke`, which pulls each particle toward the `velocity` grid of the `Smoke Object`'s Pyro
  Simulation (empty: this object's own smoke, when a Pyro Simulation comes before it; with no
  velocity grid it does nothing). `Ground` bounces them off the plane at `Ground Height` with
  `Bounciness` and `Friction`.
- **Look**: points with `radius` (`Size`, less by up to `Size Variation`, shrinking to `End
  Size` of it over the life), `age`, `life`, `id`, world-oriented `velocity`, `color` and
  `glow` (`Glow` fading by `Glow Fade`); `Display As` Points, an Icosphere or the `Instance
  Object` (scaled by the radius, tumbling at `Spin`). The default material, Pyro Particle,
  takes its colour from `color` and its emission from `glow`, on points and instances alike.
  Everything else on the object (pyro points for a Pyro Simulation after it, smoke, curves)
  passes through. About 50,000 particles step in roughly 20 ms per frame on four cores. The
  Pyro tab's Bake also bakes Pyro Particles.

**Presets fill in the panel.** Choosing a Preset on any of the modifiers copies that preset's values
into the modifier's own settings, so every preset shows the same panels with its numbers, and
anything changed afterwards is used. Custom leaves the values as they are. The presets are
stored on the modifier's node group; `pyro_tools.py` loads them when the menu changes.

**Viewing and baking: the Pyro tab.** The 3D viewport's sidebar (N) has a **Pyro** tab, which
`smoke_assets.py` installs into `scripts/startup` (it also loads the presets). **Show Flames**
switches the view to Material Preview with sharper volumes and shadowed smoke. Once a simulation
looks right, select its object, save the file and press **Bake Pyro**: the Pyro Simulation's
Bake node (between the simulation and Pyro Display) is baked over the scene's frame range into a
`pyro_bake` folder next to the file (a job with a progress bar; Esc stops it; several selected
objects bake one after another), and playback and renders read the bake. While it bakes, the
tab counts the frames written and estimates the time left. Esc stops the bake, and Blender then
keeps the frames so far as the whole bake (its progress bar still ends at 100%): the tab says
how many of the frames were baked and where playback ends. **Delete Bake** lets the simulation
run again with new settings.

**What a bake keeps: the modifier's Bake panel.** One checkbox per grid: **Density** and
**Flame** (on; all the Pyro material renders), **Temperature** and **Fuel** (off; nothing
renders them), **Velocity** (off; Cycles motion blur of the smoke, kept only within two voxels
of the kept smoke and flame). **Discard Faint Smoke** (0.0001; 0 keeps all) leaves out smoke
and flame thinner than that, which cannot be seen. Pressure is never kept. The grids pass
through the **Pyro Bake Prep** group only while the Pyro buttons bake (a hidden `Baking` input),
so the unbaked simulation looks and evaluates exactly as before; files stay 16-bit. On a
10-frame campfire test, density + flame with faint smoke discarded is 11% of a bake of every
grid (208 kB vs 1.87 MB); on a 40-frame explosion the same recipe took 66 MB to 3.7 MB.
Change the choice before baking: a baked Bake node plays its bake whatever is set.

**Baking from the modifier tab.** Under the modifiers, the Properties editor's Modifier tab
shows a **Pyro Bake** box for the active object's Pyro Simulation, with the frame range, Bake,
Delete Bake and the same progress (Blender's own Manage > Bake panel only sets the bake folder,
and has no Bake button). Blender's own Bake button on the Bake node (Node Editor sidebar,
Node tab) also bakes the frame range, but keeps every grid: use the Pyro buttons to get the
chosen grids.

**Memory and speed.** Blender keeps every simulated frame in memory, and in this Blender a disk
bake does not change that: playing a bake loads each frame and keeps it. A frame takes about
25 bytes per stored voxel (velocity is half of it; pressure stays on the GPU). Baking still saves
simulating again, and bake files are written in 16-bit precision (half the size, differences of
about 5e-4; `MANTA_BAKE_HALF=0` writes full precision).

The Pyro Simulation modifier's **Speed** panel holds the settings that trade look for time and
memory (all GPU only; the defaults change nothing):

- **Open Borders**: smoke and heat leave through the sides and top; the floor stays solid. With
  closed borders a long explosion fills the whole box, and every filled brick costs time.
- **Smoke Fade** and **Heat Fade**: fractions lost per second. Thin smoke disappears and stops
  being simulated; cooling gas stops accelerating, which keeps the substeps down.
- **Pressure Quality**: High (6 multigrid cycles), Medium (4, about a quarter faster per step with
  under 1% difference) or Low (3).
- **Smoke Threshold**: what counts as empty. 0.001 is hardly visible, 0.01 drops faint wisps.
- **Directional Margin**: pads the simulated bricks only where smoke is heading (10-20% fewer
  while a plume grows; fine swirls differ slightly).
- **Fast Turbulence**: turbulence once per step instead of twice.
- **Half Precision**: 16-bit storage on the GPU; half the GPU memory and less memory traffic,
  differences like one pressure cycle fewer. Use Pressure Quality Medium or Low with it.
- **Store Velocity**: off halves the frame cache, without render motion blur of the smoke.
- **Batch GPU Work**: on by default; identical results.

Always on, with identical results: output grids are built and sources read leaf by leaf on all
CPU cores, the advected channels share one trace, the activity readback rides on the step's own
submission, the node downloads only the channels it shows, transfers reuse one staging buffer,
unchanged colliders are not set up again, the Pyro Point Source evaluates all five source grids
in one pass, the Pyro Emitter builds only the bursts that are live, and emitters stop producing
points once their bursts and trails are over.

Inside, each modifier is one row of blocks passing one Settings bundle; every block is in the node
editor's **Add > Pyro** menu: Pyro Emitter Preset, Pyro Burst, Pyro Fill, Pyro Particle Source,
Pyro Preset, Pyro Gather, Pyro Domain, Pyro Colliders, Pyro Solver, Pyro Display, Pyro Bake
Prep, Pyro Point Source, Pyro Collider and Turbulence Layer.

`blender/tests/smoke_modifier_tests.py` checks the installed assets, smoke rising, a moving
emitter's trail, a collider holding smoke back, a setting changed mid-simulation, the Campfire's
flame, the Explosion's spread, the burst's shape (spikes, outward motion, growing fast then
slower, stopping after its duration), an emitter moving 1.5 m/s giving its points exactly that,
an Emitters collection, plain smoke from a mesh without emitters, Turbulence Layer chains, and
Pyro Particles (falling under gravity and bouncing, inheriting a moving emitter's and pyro
points' velocity, dying after their lifetime while shrinking and fading, following a wind
volume and a Pyro Simulation's smoke, the presets, and 50k particles per frame):

```sh
blender -b --factory-startup --python blender/tests/smoke_modifier_tests.py
```

Adding the modifier from the menu cannot be exercised in background mode, where the asset
library does not load; the test checks the metadata the menu reads instead.

## Sparse GPU mode

With the `Sparse GPU` input on, the node runs this repository's sparse brick-grid solver instead
of Mantaflow (see `docs/gpu-sparse-solver.md`):

- Only bricks of 8×8×8 voxels near smoke or heat are simulated. Air elsewhere is open (pressure
  zero), not part of a closed box; the outermost voxel layer of the domain is still a wall.
- Advection-reflection steps, MacCormack advection with a midpoint trace, and six multigrid
  cycles per projection. Advection keeps the totals of density and temperature. A `CFL` of 6
  suits it; the Mantaflow default of 2 works but costs three times as many substeps.
- `Sources` takes a volume whose float grids `density`, `temperature` and `fuel` are emitted
  every step, for example made with Mesh to Density Grid and Store Named Grid. By default they
  are raised to the source's values; `Add Sources` adds them per second instead. An optional
  vector grid `velocity` (world units per second) is set where they emit.
- A float grid `divergence` in `Sources` (1/s) makes the gas expand there: the projection
  gives the flow that divergence instead of zero, which pushes gas outward as in an explosion.
- Fire: while the state has `fuel` or `flame` grids, or the sources have fuel, fuel burns at
  `Burn Rate` per second into heat (`Flame Heat` per unit) and smoke (`Flame Smoke` per unit);
  `Gas Release` makes it expand by that much per unit of fuel burnt.
  The `flame` grid is the fuel burning (up to 1); it rises with the hot gas and fades at
  `Flame Cooling` per second once the fuel is gone. The output then carries `fuel` and `flame`
  grids too.
- `Colliders` takes a volume whose float grid `obstacle` marks solid voxels (above 0.5) and an
  optional vector grid `velocity` (world units per second) for their motion. It is read every
  frame, so an animated collider moves; smoke inside voxels that become solid is dropped.
- `Turbulence` adds a swirling noise force (world units per second squared; compare it with
  gravity times the buoyancy), with `Turbulence Scale` (swirl size), `Turbulence Speed`
  (pattern changes per second), `Turbulence Seed`, and `Turbulence Mask`, the density at which it
  reaches full strength (0 stirs all simulated air, which spreads the smoke through the domain).
  Connect Scene Time's Seconds to `Time` so the pattern moves. `Turbulence Layers` takes more
  layers, one point each (attributes `strength`, `scale`, `speed`, `seed`, `mask`: 0 none,
  1 density, 2 temperature, 3 flame, 4 speed; `mask_level`, `invert`), applied in point order
  after the first; Turbulence Layer node groups build it.
- Grids in `Sources` and `Colliders` may use any transform: each active voxel goes to the
  nearest domain voxel, so a voxel size equal to the domain's gives the cleanest result. In
  Mantaflow mode both inputs are ignored with a warning.
- `Pressure Accuracy`, `Multigrid` and `Pressure Iteration Factor` are unused; `Pressure
  Iterations` reports the six cycles and `Active Bricks` the bricks of the last substep.
- GPU work holds a lock, so zones run one at a time on the GPU and never share state.
- Without a usable Vulkan device, or in a build without the kernels, the node runs the solver's
  CPU reference instead (single-threaded and slow) and says so in a warning.

`blender/tests/make_sparse_demo.py` writes a demo file with an Explosion, a Fireball, a Ground
Blast and a Campfire under a plate, each a Pyro Emitter followed by a Pyro Simulation:

```sh
blender -b --factory-startup --python blender/tests/make_sparse_demo.py -- pyro_demo.blend
```

Only the blocks with smoke cross OpenVDB: the state is read and written brick by brick (8³, like
OpenVDB's leaves), and sources and colliders go straight into bricks. Up to four GPU solvers
live for the whole process; when a node's input is exactly the state one of them wrote last
(tagged with an id in the density grid's metadata, same grid trees, same resolution), that
solver continues without an upload. The info line says "state kept on the GPU" or "state
uploaded". The output still holds the whole state, so display and baking are unchanged.

## Node contract

`Gas Simulation Step` is intended for a Geometry Nodes Simulation Zone:

1. Connect the zone's initial/previous volume state to `State`.
2. Connect Simulation Input's `Delta Time` to the node's `Delta Time`.
3. Connect the node's `State` to Simulation Output.
4. Use `Get Named Grid` to inspect or render `density`, `temperature`, `velocity`, and `pressure`.

The input volume may omit any of those grids; missing grids are initialized to zero. Present grids
must have the expected float or float-vector type, match the requested origin and uniform
voxel-size transform (OpenVDB's transform comparison, which tolerates float rounding), and have no
active voxels outside the configured domain. The node does not resample mismatched grids.

The output is a new volume containing the four named grids. It is explicit Geometry Nodes state,
so the Simulation Zone owns baking, reuse, interpolation, and invalidation. There is no separate
solver cache path and no hidden solver singleton. Each call reconstructs its solver and grids from
the input state; independent zones therefore do not share solver ownership.

### Velocity layout

The output `velocity` grid is the solver's own **staggered** (MAC) field in world units per second,
tagged with OpenVDB's `GRID_STAGGERED` class, the same convention as the legacy fluid cache.
Component `c` of voxel `(i, j, k)` is the velocity through that voxel's lower face along axis `c`,
so it is offset by half a voxel from the voxel center along `c`.

On input, a `velocity` grid tagged as staggered is taken as solver state unchanged. Any other
vector grid is treated as an authored cell-centered velocity and averaged onto faces once. That
path is for initial conditions and for velocity edited inside the zone; it is lossy by nature.

The state was originally exchanged cell-centered in both directions. Averaging faces to centers
and back every frame is a low-pass filter on the velocity field: measured against the legacy
solver from identical state, it removed about 14% of the kinetic energy in one frame and 42% in 20.
With the staggered state the node reproduces the legacy solver (see below), and two calls of half
a frame are bitwise identical to one call taking the same two substeps.

Gravity is converted from world units per second squared to cells per second squared.

## Solver scope

The frame-local loop uses:

- CFL-limited substeps with a hard maximum and exact frame-time accounting.
- MacCormack advection for density, temperature, and velocity.
- Density and heat buoyancy.
- Closed wall boundaries.
- Pressure projection by multigrid-preconditioned conjugate gradients with closed-domain
  pressure fixing. MIC preconditioning is available through the `Multigrid` input.
- Finite-value checks and pass-through of the original state on failure.

The engine does not call Mantaflow's `solvePressure`. Both of that function's multigrid modes go
through `solvePressureSystem`, which reads and writes a process-global `std::map` keyed by solver
pointer without synchronization, which is not an acceptable ownership model for independent
Simulation Zone instances that may evaluate concurrently. Instead the engine performs the same
steps itself (right-hand side, Laplace matrix, pressure pinning, preconditioned CG, velocity
correction) with Mantaflow's `GridMg` and `GridCg` classes, and constructs and destroys the
multigrid inside the call. The multigrid hierarchy is therefore rebuilt every substep.

The node reports substeps, sampled maximum velocity, OpenVDB import time, engine solve time,
OpenVDB export time, and the largest pressure iteration count and final residual of any substep.
If a substep stops at its iteration limit before reaching `Pressure Accuracy`, the state still
advances and the node adds a warning. The limit is 100 iterations with multigrid, as in Mantaflow,
and `Pressure Iteration Factor` times the largest resolution with MIC.

### Mapping from legacy Fluid modifier settings

For a domain whose longest side is `L` world units, the legacy solver's smoke buoyancy matches
`Density Buoyancy = Buoyancy Density / L` and `Heat Buoyancy = Buoyancy Heat / L`, with `Gravity`
set to the scene gravity. The legacy solver's heat grid is twice the value its Python `heat_grid`
property returns.

## Deliberate limitations

This is a correctness-first CPU prototype, not a feature-complete replacement for the Fluid
modifier:

- No emission or source operators, obstacles beyond the closed boundary, fire, colors, liquid,
  vorticity confinement, secondary particles, or effector/force-field compatibility.
- No moving adaptive domain and no solver allocation or multigrid hierarchy retained between
  calls.
- No activity-mask pressure culling. Pressure remains globally coupled.
- No GPU execution or claim that NanoVDB is a mutable solver layout.
- No custom disk cache. Simulation Zone baking owns persistence.

## Tests

### Compiled-engine tests

The reusable engine harness builds Blender's actual pinned `extern/mantaflow` library through its
official CMake source list, then builds and tests the node-local engine API. It requires CMake
3.22 or newer, Git, a C++20 compiler, TBB, Python development files, and Zlib.

```sh
cmake -S blender/tests -B build-gas-engine \
  -DBLENDER_SOURCE_DIR=/path/to/pinned/blender \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build-gas-engine
ctest --test-dir build-gas-engine --output-on-failure
```

Twelve runtime tests cover zero-time pass-through, stationary fluid interiors, heat buoyancy and
retained pressure, CFL frame completion, atomic substep-limit failure, non-finite input rejection,
independent sequential states, exact resumption from the staggered state, interpretation of the
velocity layout flag, agreement of the two preconditioners with reported convergence, reporting of
an exhausted iteration limit, and the velocity layout reported after a failure.

### In-Blender runtime tests

These need a Blender binary built from the patched pinned source. They build Simulation Zone node
trees from Python, inject dense initial state through a data mesh, and read the grids back for
NumPy comparison.

```sh
blender -b --factory-startup --python blender/tests/gas_node_runtime_tests.py
blender -b --factory-startup --python blender/tests/gas_node_legacy_compare.py -- --horizons 1 5 20 60
blender -b --factory-startup --python blender/tests/gas_node_timings.py -- --res 32 64 96 128 --legacy
```

`gas_node_runtime_tests.py` runs nineteen tests and exits non-zero on failure:

| Test | What it establishes |
| --- | --- |
| node is registered | The node type exists with the expected sockets. |
| zero time start frame | The zone's start frame (`Delta Time` 0) returns the input volume bit for bit, no solver work. |
| smoke advances and rises | 24 frames of buoyant smoke: four finite grids, rises against gravity, pressure retained, no flow through closed walls, divergence-free state. |
| no buoyancy keeps interior at rest | Without forces velocity stays exactly zero and interior density is unchanged; one full-frame step. |
| buoyancy opposes gravity direction | Heat buoyancy with +X gravity accelerates along -X only; negative density buoyancy sinks. |
| CFL substeps | A 3.2 cells-per-frame swirl at CFL 1 is subdivided; `Max Velocity` is in world units; a large CFL takes one step. |
| substep limit passes state through | Exhausting `Max Substeps` reports the error, returns the input volume unchanged, zeroes diagnostics. |
| transform and type rejection | Wrong voxel size, wrong origin, integer density grid, and active voxels outside the domain are each rejected with pass-through. |
| bake save reload | Packed and disk bakes: after saving and reopening, frames read in random order equal the live simulation bit for bit. |
| two independent zones | Two zones with different resolution, transform, gravity, and CFL in one tree equal their isolated runs bit for bit. |
| pressure preconditioners and diagnostics | Multigrid and MIC agree to 1e-3 of peak velocity and both report iterations and a converged residual; multigrid needs fewer iterations; a starved MIC solve advances the state and raises the convergence warning. |
| reruns are reproducible | Restarting the zone reproduces the state bit for bit. |
| matches legacy solver | See the next section; asserts relative errors below 1e-3 after 1 frame and 1e-2 after 6. |
| sparse gpu advances and rises | Sparse GPU mode for 15 frames: finite grids, smoke rises, active bricks reported, density total held to 1e-3, no flow through the closed walls. Logs whether the GPU or the CPU fallback ran. |
| sparse gpu obstacle | A plate in `Colliders` above the smoke: no smoke enters it, it shelters the space above, the density total is held. |
| sparse gpu moving collider | A plate animated by the frame number rises through the smoke: no smoke inside it, its faces move at its velocity, the smoke is pushed up. |
| sparse gpu sources | A sphere in `Sources` emits into an empty scene: raised values equal the source exactly, and with `Add Sources` the total matches the rate. |
| sparse gpu turbulence | Turbulence visibly changes the plume (relative L2 above 0.05) and the density total is held. |
| sparse gpu keeps state | The first step uploads, later ones keep the state on the GPU; a second zone with another resolution in between leaves the first zone's result bit for bit the same. |

## Validation performed

Environment: Ubuntu 24.04, 4 cores (Intel Xeon 2.1 GHz), Clang 18.1.3 (the pinned source rejects
GCC older than 14), Blender's precompiled `lib/linux_x64` libraries at the pinned submodule
commit.

- **Full patched Blender build and link.** `blender_lite.cmake` with `WITH_HEADLESS`,
  `WITH_MOD_FLUID`, `WITH_OPENVDB`, `WITH_OPENVDB_BLOSC`, `WITH_TBB`, and `WITH_PYTHON_INSTALL`
  enabled, `Release`. All 4878 build steps completed, the `blender` target linked and installed,
  and the binary reports `Blender 5.4.0 Alpha`. No compiler warnings came from the overlay
  sources. This is a headless build without Cycles or a window system.
- **In-Blender runtime tests.** 13 of 13 pass in that binary. Separately, the `.vdb` files of
  the disk bake were inspected and carry the `staggered` grid class for the velocity grid.
- **Engine tests.** 12 of 12 pass against the pinned Mantaflow library, in a Debug build with GCC
  13.3 and in an ASan/UBSan build, with `-Wall -Wextra -Werror` on the engine and test sources.
- **Standalone suites.** Activity-mask and gas-step driver suites pass.
- **Installer.** Dry run and application to the pinned checkout succeed; a second application is
  refused; `git diff --check` is clean; the installed tree is byte-identical to the tree that was
  built and tested.

### Agreement with the legacy gas solver

`gas_node_legacy_compare.py` runs the legacy Fluid modifier on a 32³ closed domain restricted to
the node's feature set (no vorticity, dissolve, or noise), hands its state at frame 6 to the node,
and advances both. Both take one solver step per frame, which the script verifies by counting
legacy steps.

| Frames after handover | Density rel. L2 | Temperature rel. L2 | Velocity rel. L2 | Kinetic energy ratio |
| --- | --- | --- | --- | --- |
| 1 | 8.3e-07 | 7.1e-07 | 7.5e-07 | 1.000 |
| 5 | 5.2e-06 | 4.4e-06 | 3.5e-06 | 1.000 |
| 20 | 3.0e-05 | 2.4e-05 | 1.5e-05 | 1.000 |
| 60 | 2.6e-02 | 2.7e-02 | 1.4e-02 | 1.000 |

The first frames agree to single-precision round-off. The legacy solver keeps its multigrid
hierarchy between steps and the node rebuilds it, and the flow amplifies that difference over
time. With the MIC preconditioner the velocity error is 2e-5 after 5 frames and 1e-3 after 20.
This is agreement on one scene at one resolution for the supported feature subset, with one
solver step per frame; it is not a general equivalence proof.

Two behaviors of the legacy solver matter when comparing:

- With **Adaptive Time Steps disabled** at 30 fps the pinned legacy loop takes **two** full solver
  steps per frame. It passes Mantaflow a time step rounded to six decimals (`0.083333`), which is
  just short of the frame length, so its `while` loop runs again. The comparison therefore keeps
  adaptive time steps enabled.
- MacCormack advection does not conserve mass. In the legacy run total density changes by -4%
  over 20 frames and +31% over 60; the node tracks it (mass ratio 1.00 and 1.02).

### Timings

`gas_node_timings.py --legacy`, 4 threads. The legacy modifier emits once and runs 20 frames; the
node starts from the legacy state with equivalent parameters and the same CFL number (2.0), so
both integrate the same flow. Per-frame columns are medians; totals are over the 20 frames.

| Resolution | Import (ms) | Solve (ms) | Export (ms) | CG iterations | Node total (s) | Node substeps | Legacy total (s) | Legacy steps | Node with MIC total (s) | MIC CG iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32³ | 0.8 | 32 | 1.2 | 5 | 0.7 | 20 | 1.0 | 20 | – | – |
| 64³ | 4.9 | 288 | 4.7 | 6 | 5.5 | 34 | 5.6 | 33 | 9.1 | 60 |
| 96³ | 17.5 | 976 | 14.2 | 6 | 18.5 | 36 | 17.2 | 36 | 38.8 | 48 |
| 128³ | 38.8 | 3312 | 33.1 | 6 | 59.7 | 51 | 57.5 | 51 | 150.5 | 61 |

- OpenVDB import and export together are about 2% of a frame.
- With multigrid the node takes the same number of substeps as the legacy solver and about the
  same time: 0.7 times the legacy total at 32³ and 0.98 to 1.07 times at 64³ to 128³.
- With MIC, the previous default, it took 1.7 to 2.7 times the legacy total on the same flow.

The node is therefore at parity with the legacy solver on this scene, not faster. The two frame
times also do not contain the same work: the legacy frame includes flow-object processing, cache
writes, and a shadow grid; the node frame includes OpenVDB conversion and rebuilding the solver,
its grids, and the multigrid hierarchy on every call. These are measurements of one small scene
on one machine.

## Remaining validation

Not done, and not claimed:

- A full-feature Blender build (window system, Cycles). The node has not been used interactively
  or rendered.
- Sanitizer validation of the Blender process or the Geometry Nodes adapter. One memory bug in
  the adapter (an unowned grid reference being released) was found and fixed through Blender's
  own assertion; the adapter has not been run under ASan.
- Thread-safety under a concurrent legacy Fluid bake. Mantaflow's `PbClass` instance list is a
  process-global vector that the engine's grid destructors read.
- Evidence that two zones in one tree were actually evaluated concurrently in the test.
- Legacy agreement at other resolutions, with multiple substeps per frame, or on non-cubic
  domains. The matched timing runs take the same number of substeps as the legacy solver, but
  their grids were not compared.
- Platforms other than Linux x86-64, and compilers other than Clang 18 (GCC 13 for the engine
  harness).
