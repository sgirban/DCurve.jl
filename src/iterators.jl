"""
    signed_area(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2))

Compute the signed polygon area of `c` in the 2D coordinate plane `(i, j)`.
Positive values indicate counter-clockwise orientation; negative values indicate
clockwise orientation.
"""
function signed_area(c::DiscreteCurve{T}; plane::Tuple{Int, Int} = (1, 2)) where {T}
    D, M = size(c.points)
    ix, iy = plane
    (1 <= ix <= D && 1 <= iy <= D && ix != iy) ||
        throw(ArgumentError("Invalid projection plane $plane for $(D)D curve."))
    M < 2 && return zero(float(T))

    acc = zero(float(T))
    @inbounds for k in 1:(M - 1)
        acc += c.points[ix, k] * c.points[iy, k + 1] - c.points[ix, k + 1] * c.points[iy, k]
    end
    if isclosed(c) && M >= 3
        @inbounds acc += c.points[ix, M] * c.points[iy, 1] - c.points[ix, 1] * c.points[iy, M]
    end
    return acc / 2
end

"""
    orientation(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2)) -> Symbol

Return the geometric winding orientation of `c` in `plane`:
- `:clockwise` (negative signed area)
- `:counterclockwise` (positive signed area)
- `:collinear` (zero signed area)
- `:none` (1D curves)
"""
function orientation(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2))
    ndim(c) < 2 && return :none
    area = signed_area(c; plane = plane)
    area < 0 && return :clockwise
    area > 0 && return :counterclockwise
    return :collinear
end

"""
    isclockwise(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2)) -> Bool

Return `true` if the vertices of `c` are ordered clockwise in `plane`.
"""
isclockwise(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2)) =
    orientation(c; plane = plane) === :clockwise

"""
    iscounterclockwise(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2)) -> Bool

Return `true` if the vertices of `c` are ordered counter-clockwise in `plane`.
"""
iscounterclockwise(c::DiscreteCurve; plane::Tuple{Int, Int} = (1, 2)) =
    orientation(c; plane = plane) === :counterclockwise

function _should_reverse(c::DiscreteCurve, dir::Symbol, plane::Union{Nothing, Tuple{Int, Int}})
    if dir === :forward || dir === :fwd
        return false
    elseif dir === :reverse || dir === :rev || dir === :backward
        return true
    elseif dir === :clockwise || dir === :cw
        eff_plane = plane === nothing ? (ndim(c) == 2 ? (1, 2) : nothing) : plane
        eff_plane === nothing && return false
        return orientation(c; plane = eff_plane) === :counterclockwise
    elseif dir === :counterclockwise || dir === :ccw
        eff_plane = plane === nothing ? (ndim(c) == 2 ? (1, 2) : nothing) : plane
        eff_plane === nothing && return true
        return orientation(c; plane = eff_plane) === :clockwise
    else
        throw(ArgumentError(
            "Unknown traversal orientation :$dir. Use :clockwise (:cw), :counterclockwise (:ccw), :forward, or :reverse."
        ))
    end
end

struct CurvePointsIterator{T, A<:AbstractMatrix{T}}
    points::A
    reversed::Bool
end

"""
    pointsof(c::DiscreteCurve, dir::Symbol = :clockwise; plane = nothing)

Return a zero-allocation lazy iterator over the vertices of `c` as coordinate views.

# Orientation Modes (`dir`)
- `:clockwise` (default, alias `:cw`): traverses clockwise in 2D (automatically reversing
  counter-clockwise curves), or forward in storage order for `D != 2` unless `plane = (i, j)` is given.
- `:counterclockwise` (alias `:ccw`): traverses counter-clockwise in 2D (or reverse in `D != 2`).
- `:forward` (alias `:fwd`): traverses in exact stored index order `1:npoints(c)`.
- `:reverse` (alias `:rev`): traverses in reverse stored index order `npoints(c):-1:1`.
"""
function pointsof(c::DiscreteCurve, dir::Symbol = :clockwise; plane::Union{Nothing, Tuple{Int, Int}} = nothing)
    rev = _should_reverse(c, dir, plane)
    return CurvePointsIterator(c.points, rev)
end

Base.IteratorSize(::Type{<:CurvePointsIterator}) = Base.HasLength()
Base.IteratorEltype(::Type{<:CurvePointsIterator}) = Base.HasEltype()
Base.length(it::CurvePointsIterator) = size(it.points, 2)
Base.isempty(it::CurvePointsIterator) = size(it.points, 2) == 0
Base.firstindex(::CurvePointsIterator) = 1
Base.lastindex(it::CurvePointsIterator) = length(it)

function Base.eltype(::Type{CurvePointsIterator{T, A}}) where {T, A}
    return Base.promote_op(view, A, Colon, Int)
end

@inline function Base.getindex(it::CurvePointsIterator, k::Int)
    M = size(it.points, 2)
    @boundscheck (1 <= k <= M) || throw(BoundsError(it, k))
    idx = it.reversed ? (M - k + 1) : k
    return @view it.points[:, idx]
end

@inline function Base.iterate(it::CurvePointsIterator, state::Int = 1)
    M = size(it.points, 2)
    state > M && return nothing
    idx = it.reversed ? (M - state + 1) : state
    return (@view it.points[:, idx]), state + 1
end
struct CurveEdgesIterator{T, A<:AbstractMatrix{T}}
    points::A
    closed::Bool
    reversed::Bool
end

"""
    edgesof(c::DiscreteCurve, dir::Symbol = :clockwise; plane = nothing)

Return a zero-allocation lazy iterator yielding `(p_start, p_end)` vertex-view pairs
for each directed segment of `c`. Closed curves automatically include the wrap-around edge.

Supports the same `dir` orientations as [`pointsof`](@ref):
`:clockwise` (default), `:counterclockwise`, `:forward`, and `:reverse`.
"""
function edgesof(c::DiscreteCurve, dir::Symbol = :clockwise; plane::Union{Nothing, Tuple{Int, Int}} = nothing)
    rev = _should_reverse(c, dir, plane)
    return CurveEdgesIterator(c.points, isclosed(c), rev)
end

Base.IteratorSize(::Type{<:CurveEdgesIterator}) = Base.HasLength()
Base.IteratorEltype(::Type{<:CurveEdgesIterator}) = Base.HasEltype()

@inline function Base.length(it::CurveEdgesIterator)
    M = size(it.points, 2)
    M < 2 && return 0
    return it.closed ? M : M - 1
end

Base.isempty(it::CurveEdgesIterator) = length(it) == 0
Base.firstindex(::CurveEdgesIterator) = 1
Base.lastindex(it::CurveEdgesIterator) = length(it)

function Base.eltype(::Type{CurveEdgesIterator{T, A}}) where {T, A}
    V = Base.promote_op(view, A, Colon, Int)
    return Tuple{V, V}
end

@inline function _edge_vertex_indices(M::Int, reversed::Bool, k::Int)
    if !reversed
        i1 = k
        i2 = k == M ? 1 : k + 1
    else
        i1 = M - k + 1
        i2 = i1 == 1 ? M : i1 - 1
    end
    return i1, i2
end

@inline function Base.getindex(it::CurveEdgesIterator, k::Int)
    n_edges = length(it)
    @boundscheck (1 <= k <= n_edges) || throw(BoundsError(it, k))
    M = size(it.points, 2)
    i1, i2 = _edge_vertex_indices(M, it.reversed, k)
    return (@view it.points[:, i1]), (@view it.points[:, i2])
end

@inline function Base.iterate(it::CurveEdgesIterator, state::Int = 1)
    state > length(it) && return nothing
    M = size(it.points, 2)
    i1, i2 = _edge_vertex_indices(M, it.reversed, state)
    return ((@view it.points[:, i1]), (@view it.points[:, i2])), state + 1
end