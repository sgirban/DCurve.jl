# Plotting

Publication-grade plotting for 1D, 2D, and 3D `DiscreteCurve` objects via lightweight package extensions (`DCurveMakieExt` for `Makie` / `CairoMakie` / `GLMakie`, and `DCurvePlotsExt` for `Plots`).

## Usage

```julia
using DCurve
using CairoMakie # or GLMakie, Makie, or Plots

c = spiral_curve(200; turns = 3.0)
curveplot(c; show_vertices = true, show_endpoints = true, show_direction = true)
```

## API Reference

```@docs
curveplot
DCurve.DCURVE_PALETTE
```
