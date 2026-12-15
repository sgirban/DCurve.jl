"""
    centroid(c::DiscreteCurve) -> Vector

Compute the arithmetic mean (center of mass of vertices) of `c`.
"""
function centroid(c::DiscreteCurve{T}) where {T}
    D, M = size(c.points)
    M == 0 && throw(ArgumentError("Cannot compute centroid of an empty curve."))
    return vec(sum(c.points; dims = 2)) ./ T(M)
end

function _resolve_pivot(c::DiscreteCurve{T}, pivot) where {T}
    D = ndim(c)
    pivot === nothing && return zeros(T, D)
    pivot === :centroid && return centroid(c)
    length(pivot) == D || throw(DimensionMismatch("Pivot length ($(length(pivot))) must match curve dimension ($D)."))
    return T[T(x) for x in pivot]
end

"""
    translate!(c::DiscreteCurve, v) -> DiscreteCurve
    translate(c::DiscreteCurve, v) -> DiscreteCurve

Shift all vertices of `c` by displacement vector `v` (in-place or returning a new curve).
"""
function translate!(c::DiscreteCurve{T}, v::Union{AbstractVector, Tuple}) where {T}
    D = ndim(c)
    length(v) == D || throw(DimensionMismatch("Translation vector length ($(length(v))) must match curve dimension ($D)."))
    shift = T[T(x) for x in v]
    c.points .+= shift
    return c
end

translate!(c::DiscreteCurve{T}, δ::Number) where {T} = translate!(c, (δ,))

function translate(c::DiscreteCurve, v)
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return translate!(out, v)
end

"""
    center!(c::DiscreteCurve) -> DiscreteCurve
    center(c::DiscreteCurve) -> DiscreteCurve

Translate `c` so that its [`centroid`](@ref) lies at the origin.
"""
center!(c::DiscreteCurve) = translate!(c, -centroid(c))
center(c::DiscreteCurve) = translate(c, -centroid(c))

"""
    scale!(c::DiscreteCurve, s; pivot = nothing) -> DiscreteCurve
    scale(c::DiscreteCurve, s; pivot = nothing) -> DiscreteCurve

Scale `c` by a uniform scalar `s::Number` or per-axis factors `s::Union{AbstractVector, Tuple}`.
Set `pivot = :centroid` to scale around the curve's centroid, or pass a coordinate vector `p`
to compute `p + s .* (x - p)`.
"""
function scale!(c::DiscreteCurve{T}, s::Number; pivot = nothing) where {T}
    st = T(s)
    if pivot === nothing
        c.points .*= st
    else
        p = _resolve_pivot(c, pivot)
        c.points .= p .+ st .* (c.points .- p)
    end
    return c
end

function scale!(c::DiscreteCurve{T}, s::Union{AbstractVector, Tuple}; pivot = nothing) where {T}
    D = ndim(c)
    length(s) == D || throw(DimensionMismatch("Scale vector length ($(length(s))) must match curve dimension ($D)."))
    sv = T[T(x) for x in s]
    if pivot === nothing
        c.points .*= sv
    else
        p = _resolve_pivot(c, pivot)
        c.points .= p .+ sv .* (c.points .- p)
    end
    return c
end

function scale(c::DiscreteCurve, s; pivot = nothing)
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return scale!(out, s; pivot = pivot)
end

"""
    rotate!(c::DiscreteCurve, R::AbstractMatrix; pivot = nothing) -> DiscreteCurve
    rotate(c::DiscreteCurve, R::AbstractMatrix; pivot = nothing) -> DiscreteCurve

Apply an orthogonal/linear transformation matrix `R` (`D × D`) to `c`, optionally around `pivot`
(`nothing`, `:centroid`, or a `D`-element point). Compatible with `Rotations.jl` types
(`RotMatrix`, `QuatRotation`, `AngleAxis`, `RotXYZ`).
"""
function rotate!(c::DiscreteCurve{T}, R::AbstractMatrix; pivot = nothing) where {T}
    D = ndim(c)
    size(R) == (D, D) || throw(DimensionMismatch("Rotation matrix size $(size(R)) must be ($D, $D)."))
    RT = Matrix{T}(R)
    if pivot === nothing
        c.points .= RT * c.points
    else
        p = _resolve_pivot(c, pivot)
        c.points .= p .+ RT * (c.points .- p)
    end
    return c
end

function rotate(c::DiscreteCurve, R::AbstractMatrix; pivot = nothing)
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return rotate!(out, R; pivot = pivot)
end

"""
    rotate!(c::DiscreteCurve, θ::Real; pivot = nothing) -> DiscreteCurve
    rotate(c::DiscreteCurve, θ::Real; pivot = nothing) -> DiscreteCurve

Rotate a 2D curve counter-clockwise by angle `θ` (in radians), optionally around `pivot`.
"""
function rotate!(c::DiscreteCurve{T}, θ::Real; pivot = nothing) where {T}
    ndim(c) == 2 || throw(ArgumentError("Scalar angle rotation requires a 2D curve (got $(ndim(c))D)."))
    s, cs = sincos(T(θ))
    R = T[cs -s; s cs]
    return rotate!(c, R; pivot = pivot)
end

rotate(c::DiscreteCurve, θ::Real; pivot = nothing) = rotate!(DiscreteCurve(copy(c.points); closed = isclosed(c)), θ; pivot = pivot)

"""
    rotate!(c::DiscreteCurve, axis::Union{AbstractVector, Tuple}, θ::Real; pivot = nothing) -> DiscreteCurve
    rotate(c::DiscreteCurve, axis::Union{AbstractVector, Tuple}, θ::Real; pivot = nothing) -> DiscreteCurve

Rotate a 3D curve around `axis` by `θ` radians using Rodrigues' rotation formula, optionally around `pivot`.
"""
function rotate!(c::DiscreteCurve{T}, axis::Union{AbstractVector, Tuple}, θ::Real; pivot = nothing) where {T}
    ndim(c) == 3 || throw(ArgumentError("Axis-angle rotation requires a 3D curve (got $(ndim(c))D)."))
    length(axis) == 3 || throw(DimensionMismatch("Rotation axis must have 3 components."))
    k = T[T(axis[1]), T(axis[2]), T(axis[3])]
    nrm = norm(k)
    iszero(nrm) && throw(ArgumentError("Rotation axis cannot be the zero vector."))
    k ./= nrm

    s, cs = sincos(T(θ))
    one_c = one(T) - cs
    kx, ky, kz = k[1], k[2], k[3]
    R = T[
        cs + kx^2 * one_c        kx * ky * one_c - kz * s   kx * kz * one_c + ky * s;
        ky * kx * one_c + kz * s   cs + ky^2 * one_c        ky * kz * one_c - kx * s;
        kz * kx * one_c - ky * s   kz * ky * one_c + kx * s   cs + kz^2 * one_c
    ]
    return rotate!(c, R; pivot = pivot)
end

function rotate(c::DiscreteCurve, axis::Union{AbstractVector, Tuple}, θ::Real; pivot = nothing)
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return rotate!(out, axis, θ; pivot = pivot)
end

"""
    transform!(c::DiscreteCurve, A::AbstractMatrix, b::AbstractVector) -> DiscreteCurve
    transform(c::DiscreteCurve, A::AbstractMatrix, b::AbstractVector) -> DiscreteCurve

Apply an affine transformation `x ↦ A * x + b` to every vertex of `c`.
"""
function transform!(c::DiscreteCurve{T}, A::AbstractMatrix, b::Union{AbstractVector, Tuple}) where {T}
    D = ndim(c)
    size(A) == (D, D) || throw(DimensionMismatch("Matrix A must be ($D, $D), got $(size(A))."))
    length(b) == D || throw(DimensionMismatch("Offset b must have length $D, got $(length(b))."))
    AT = Matrix{T}(A)
    bv = T[T(x) for x in b]
    c.points .= AT * c.points .+ bv
    return c
end

function transform(c::DiscreteCurve, A::AbstractMatrix, b::Union{AbstractVector, Tuple})
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return transform!(out, A, b)
end

"""
    transform!(c::DiscreteCurve, f) -> DiscreteCurve
    transform(c::DiscreteCurve, f) -> DiscreteCurve

Apply any callable point map `f(x)` (such as a closure or a `CoordinateTransformations.jl`
`AffineMap` / `Translation` / `LinearMap`) column-by-column to `c`.
"""
function transform!(c::DiscreteCurve{T}, f) where {T}
    D, M = size(c.points)
    for j in 1:M
        y = f(view(c.points, :, j))
        length(y) == D || throw(DimensionMismatch("Map output length ($(length(y))) must match curve dimension ($D)."))
        for d in 1:D
            c.points[d, j] = T(y[d])
        end
    end
    return c
end

function transform(c::DiscreteCurve, f)
    out = DiscreteCurve(copy(c.points); closed = isclosed(c))
    return transform!(out, f)
end