# DCurve.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://sgirban.github.io/DCurve.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://sgirban.github.io/DCurve.jl/dev/)
[![Build Status](https://github.com/sgirban/DCurve.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/sgirban/DCurve.jl/actions/workflows/CI.yml?query=branch%3Amain)

`DCurve.jl` is a lightweight, type-stable Julia package for representing, generating, transforming, iterating over, persisting, and visualizing N-dimensional discrete curves (`DiscreteCurve{T, A}`) on both CPU (`Array`) and GPU (`CuArray`, `ROCArray`, etc.) backends.

## Installation

```julia
using Pkg
Pkg.add("DCurve")
```

## Quick Start

```julia
using DCurve

# Generate a 2D circle and 3D trefoil knot
c2 = circle_curve(64; radius = 2.0)
c3 = trefoil_curve(128)

# Smart indexing (modular wrap-around for closed curves)
p_last = c2[0]
p_wrap = c2[end + 1]

# Geometric transforms
c2_moved = rotate(translate(c2, [1.0, 2.0]), π / 4; pivot = :centroid)

# Zero-allocation orientation-aware iterators
for (p, q) in edgesof(c2, :clockwise)
    # process directed segment (p, q)
end

# Multi-format I/O (.dcrv, .obj, .ply, .pcd, .csv, .json, .vtp)
save_curve("trefoil.vtp", c3)
c3_loaded = load_curve("trefoil.vtp")
```

## Plotting Extensions

Plotting support is provided via lightweight package extensions (`DCurveMakieExt` and `DCurvePlotsExt`). Load your preferred backend alongside `DCurve`:

```julia
using DCurve
using CairoMakie # or GLMakie, Makie, or Plots

c = spiral_curve(200; turns = 3.0)
curveplot(c; show_vertices = true, show_endpoints = true, show_direction = true)
```
