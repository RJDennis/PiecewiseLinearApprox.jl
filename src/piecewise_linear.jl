"""
piecewise_linear_nodes(n, domain = [1.0, -1.0])

Generate `n` evenly-spaced nodes over `domain`.

# Arguments
- `n::Integer`: number of nodes; must be positive.
- `domain`: two-element vector `[ub, lb]` defining the interval.

# Returns
A `Vector` of `n` node locations sorted from smallest to largest.

# Examples
```julia
piecewise_linear_nodes(5)          # [-1.0, -0.5, 0.0, 0.5, 1.0]
piecewise_linear_nodes(3, [0.0, 1.0])  # [0.0, 0.5, 1.0]
```
"""
function piecewise_linear_nodes(n::S,domain = [1.0,-1.0]) where {S <: Integer}

  if n <= 0
    error("The number of nodes must be positive.")
  end

  if n == 1
    return [(domain[1]+domain[2])/2]
  end

  return collect(range(domain[2],domain[1],length = n))

end

"""
linear_nodes(n, domain = [1.0, -1.0])

Alias for [`piecewise_linear_nodes`](@ref).
"""
const linear_nodes = piecewise_linear_nodes

function bracket_nodes(x::AbstractVector{T}, point::R) where {T<:AbstractFloat, R<:Number}

    realpoint = real(point) # Real is used because complex numbers are occasionally used in NLboxsolve.jl
    n = length(x)

    n < 2 && error("Bracketing needs at least two nodes.")

    realpoint <= x[1] && return (1,2)
    realpoint >= x[n] && return (n-1,n)
    i = searchsortedlast(x,realpoint)
    return (i,i+1)

end

function piecewise_linear_weight(x::AbstractVector{T}, point::R, brackets::Union{AbstractVector{S},NTuple{2,S}}) where {T <: AbstractFloat, R <: Number, S <: Integer}

    w = (point - x[brackets[1]]) / (x[brackets[2]] - x[brackets[1]])

    return w

end

# The functions below evaluate the interpolant without allocating.  The brackets and weights are
# held in tuples, and the interpolant is reduced over the corners of the cell from the last
# dimension to the first, the order used by earlier versions, which held them in arrays, so the
# results are unchanged

function check_grid(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}}) where {T <: AbstractFloat, N}

  length(x) == N || error("There are $(length(x)) node vectors for a $N-dimensional array of function values.")
  @inbounds for i = 1:N
    size(y,i) == length(x[i]) || error("Dimension $i of the function values has length $(size(y,i)) but there are $(length(x[i])) nodes.")
  end

  return nothing

end

function integral_scale(integrals::T,i::S) where {T <: AbstractFloat, S <: Integer}

  return integrals

end

function integral_scale(integrals::Array{T,1},i::S) where {T <: AbstractFloat, S <: Integer}

  return integrals[i]

end

function replace_index(index::NTuple{N,S},pos::S,value::S,i::S) where {S <: Integer, N}

  if i == pos
    return value
  else
    return index[i]
  end

end

function replace_index(index::NTuple{N,S},pos::S,value::S) where {S <: Integer, N}

  # The index with element 'pos' replaced by 'value'

  return ntuple(i -> replace_index(index,pos,value,i),Val(N))

end

function interpolate_cell(y::AbstractArray{T,N},brackets::NTuple{N,Tuple{Int,Int}},w::NTuple{N,R},index::NTuple{N,Int},::Val{0}) where {T <: AbstractFloat, R <: Number, N}

  # Every dimension is indexed: the value at a corner of the cell

  return y[index...]

end

function interpolate_cell(y::AbstractArray{T,N},brackets::NTuple{N,Tuple{Int,Int}},w::NTuple{N,R},index::NTuple{N,Int},::Val{K}) where {T <: AbstractFloat, R <: Number, N, K}

  # The interpolant along dimension i, between its values at the lower and upper nodes, which
  # interpolate over the K-1 dimensions that follow.  K counts down by one in each call, so the
  # recursion is resolved when the function is compiled

  i = N - K + 1

  y_lower = interpolate_cell(y,brackets,w,replace_index(index,i,brackets[i][1]),Val(K-1))
  y_upper = interpolate_cell(y,brackets,w,replace_index(index,i,brackets[i][2]),Val(K-1))

  return convert(R,y_lower + w[i]*(y_upper - y_lower))

end

function interpolate_cell(y::AbstractArray{T,N},brackets::NTuple{N,Tuple{Int,Int}},w::NTuple{N,R},index::NTuple{N,Int},pos::S,node::Int,::Val{0}) where {T <: AbstractFloat, R <: Number, N, S <: Integer}

  return y[index...]

end

function interpolate_cell(y::AbstractArray{T,N},brackets::NTuple{N,Tuple{Int,Int}},w::NTuple{N,R},index::NTuple{N,Int},pos::S,node::Int,::Val{K}) where {T <: AbstractFloat, R <: Number, N, S <: Integer, K}

  # As above, but with dimension 'pos' held at node 'node' rather than interpolated, which gives the
  # interpolant on a face of the cell

  i = N - K + 1

  if i == pos
    return convert(R,interpolate_cell(y,brackets,w,replace_index(index,i,node),pos,node,Val(K-1)))
  else
    y_lower = interpolate_cell(y,brackets,w,replace_index(index,i,brackets[i][1]),pos,node,Val(K-1))
    y_upper = interpolate_cell(y,brackets,w,replace_index(index,i,brackets[i][2]),pos,node,Val(K-1))
    return convert(R,y_lower + w[i]*(y_upper - y_lower))
  end

end

function cell_slope(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},brackets::NTuple{N,Tuple{Int,Int}},w::NTuple{N,R},pos::S) where {T <: AbstractFloat, R <: Number, N, S <: Integer}

  # The slope of the interpolant across the cell in dimension 'pos': the difference between its
  # values on the cell's upper and lower faces in that dimension, divided by the node spacing.  The
  # brackets are found once, and each face reads half of the cell's corners

  lower, upper = brackets[pos]
  index = ntuple(i -> 1,Val(N))

  y_upper = interpolate_cell(y,brackets,w,index,pos,upper,Val(N))
  y_lower = interpolate_cell(y,brackets,w,index,pos,lower,Val(N))

  return (y_upper - y_lower)/(x[pos][upper] - x[pos][lower])

end

function cell_evaluate(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{AbstractArray{R,1},NTuple{N,R}}) where {T <: AbstractFloat, R <: Number, N}

  brackets = ntuple(i -> bracket_nodes(x[i],point[i]),Val(N))
  w        = ntuple(i -> convert(R,piecewise_linear_weight(x[i],point[i],brackets[i])),Val(N))

  return interpolate_cell(y,brackets,w,ntuple(i -> 1,Val(N)),Val(N))

end

function cell_evaluate(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{AbstractArray{R,1},NTuple{N,R}},integrals::Union{T,Array{T,1}}) where {T <: AbstractFloat, R <: Number, N}

  brackets = ntuple(i -> bracket_nodes(x[i],point[i]),Val(N))
  w        = ntuple(i -> convert(R,convert(R,piecewise_linear_weight(x[i],point[i],brackets[i]))*integral_scale(integrals,i)),Val(N))

  return interpolate_cell(y,brackets,w,ntuple(i -> 1,Val(N)),Val(N))

end

"""
piecewise_linear_evaluate(y, x, point)
piecewise_linear_evaluate(y, x)

Evaluate a piecewise linear interpolant defined by function values `y` on grid
`x` at `point`.  The multi-dimensional interpolant is constructed by successive linear
interpolation (multilinear interpolation) along each dimension.

# Arguments
- `y`: array of function values on the grid. For an N-dimensional problem `y`
  is an N-dimensional array whose size along dimension `i` equals
  `length(x[i])`.
- `x`: grid nodes — either an `NTuple` or a `Vector` of 1-D node vectors, one
  per dimension. Use [`piecewise_linear_nodes`](@ref) to generate them.
- `point`: the query location — a scalar (1-D) or a vector of length N (N-D).

When called with only `y` and `x`, returns a closure `f(point)` that evaluates
the interpolant at any `point`.

Points outside the grid are extrapolated linearly from the nearest cell rather
than clamped.

# Returns
The interpolated scalar value at `point`, or a callable when `point` is
omitted.

# Examples
```julia
x = piecewise_linear_nodes(5)
y = sin.(x)
piecewise_linear_evaluate(y, x, 0.3)   # interpolated sin(0.3)

f = piecewise_linear_evaluate(y, x)
f(0.3)                                  # same result via closure
```
"""
function piecewise_linear_evaluate(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{R,AbstractArray{R,1}}) where {T <: AbstractFloat, R <: Number, N}

  check_grid(y,x)

  return cell_evaluate(y,x,point)

end

function piecewise_linear_evaluate(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}}) where {T <: AbstractFloat, N}

  check_grid(y,x) # Checked once, when the closure is made, rather than at each evaluation

  function approximating_function(point::Union{R,Array{R,1}}) where {R<:Number}

    return cell_evaluate(y,x,point)

  end

  return approximating_function

end

function piecewise_linear_evaluate(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{R,AbstractArray{R,1}},integrals::Union{T,Array{T,1}}) where {T<:AbstractFloat,N,R<:Number}

  # This function is only needed to facilitate compatibility with SolveDSGE

  return cell_evaluate(y,x,point,integrals)

end

# Functions to handle the 1-D case

function piecewise_linear_evaluate(y::Array{T,1},x::Array{T,1},point::R) where {T <: AbstractFloat,R <: Number}

    b = bracket_nodes(x,point)
    w = piecewise_linear_weight(x,point,b)

    y_estimate = y[b[1]] + w*(y[b[2]]-y[b[1]])

    return y_estimate

end

function piecewise_linear_evaluate(y::Array{T,1},nodes::Array{T,1}) where {T <: AbstractFloat}

  function approximating_function(point::R) where {R<:Number}

      return piecewise_linear_evaluate(y,nodes,point)

  end

  return approximating_function

end

# Function to transform from one uniform grid to another

function reshaped_size(z::AbstractArray{T,N},m::S,d::S,i::S) where {T <: AbstractFloat, S <: Integer, N}

  if i == d
    return m
  else
    return size(z,i)
  end

end

function reshape_dimension(z::AbstractArray{T,N},old_nodes::Array{T,1},new_nodes::Array{T,1},d::S) where {T <: AbstractFloat, S <: Integer, N}

  # Interpolates z along dimension d, from old_nodes to new_nodes.  The arrays are viewed as
  # (before, d, after) blocks, where 'before' and 'after' combine the dimensions on either side of d,
  # and the loops run in memory order

  m      = length(new_nodes)
  before = 1
  for i = 1:d-1
    before *= size(z,i)
  end
  after = 1
  for i = d+1:N
    after *= size(z,i)
  end

  lower = Array{Int,1}(undef,m)
  upper = Array{Int,1}(undef,m)
  w     = Array{T,1}(undef,m)
  for j = 1:m
    brackets = bracket_nodes(old_nodes,new_nodes[j])
    lower[j] = brackets[1]
    upper[j] = brackets[2]
    w[j]     = piecewise_linear_weight(old_nodes,new_nodes[j],brackets)
  end

  z_new = Array{T,N}(undef,ntuple(i -> reshaped_size(z,m,d,i),Val(N)))

  z_block     = reshape(z,before,size(z,d),after)
  z_new_block = reshape(z_new,before,m,after)

  @inbounds for c = 1:after
    for j = 1:m
      for a = 1:before
        z_lower = z_block[a,lower[j],c]
        z_new_block[a,j,c] = z_lower + w[j]*(z_block[a,upper[j],c] - z_lower)
      end
    end
  end

  return z_new

end

function grid_reshape(f::AbstractArray{T,N},grid::NTuple{N,Array{T,1}}) where {T <: AbstractFloat, N}

  # The new grid is a tensor product, so the multilinear interpolant can be applied one dimension
  # at a time, at a cost of about 2N operations per new node rather than 2^N.  The dimensions are
  # taken from the last to the first, the order in which interpolate_cell reduces them, so the
  # result equals evaluating the interpolant at each new node

  #1. Construct the old grid

  old_grid = Array{Array{T,1},1}(undef,N)
  @inbounds for i = 1:N
    old_grid[i] = piecewise_linear_nodes(size(f,i),[grid[i][end],grid[i][1]])
  end

  #2. Interpolate along each dimension in turn

  y = f
  for d = N:-1:1
    y = reshape_dimension(y,old_grid[d],grid[d],d)
  end

  return y

end

"""
piecewise_linear_derivative(y, x, point, pos)

Compute the partial derivative of a piecewise linear interpolant with respect
to dimension `pos` at `point`.

The interpolant is linear in each coordinate inside a cell, so the partial
derivative is obtained EXACTLY as the slope across the bracketing cell in
dimension `pos`.  A previous version used a central difference with a fixed
absolute step of 1e-2, which straddles cells whenever the grid is finer than
that -- returning a smeared value rather than the interpolant's own slope --
and which ignored the scale of the domain.

At a cell boundary the derivative of a piecewise linear function is not
defined; the slope of the cell to the right is returned.

# Arguments
- `y`: N-dimensional array of function values on the grid.
- `x`: grid nodes — `NTuple` or `Vector` of 1-D node vectors.
- `point`: query location as a vector of length N.
- `pos::Integer`: index of the dimension to differentiate with respect to.

# Returns
The scalar partial derivative.

# Examples
```julia
x1 = piecewise_linear_nodes(10, [0.0, 1.0])
x2 = piecewise_linear_nodes(10, [0.0, 1.0])
y  = [sin(a + b) for a in x1, b in x2]
piecewise_linear_derivative(y, [x1, x2], [0.5, 0.5], 1)  # ∂/∂x₁
```
"""
function piecewise_linear_derivative(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{R,AbstractArray{R,1}},pos::S) where {S <: Integer, T <: AbstractFloat, R <: Number, N}

  check_grid(y,x)

  brackets = ntuple(i -> bracket_nodes(x[i],point[i]),Val(N))
  w        = ntuple(i -> convert(R,piecewise_linear_weight(x[i],point[i],brackets[i])),Val(N))

  deriv = cell_slope(y,x,brackets,w,pos)

  return deriv

end

function piecewise_linear_derivative(y::AbstractArray{T,N},x::Union{NTuple{N,Array{T,1}},Array{Array{T,1},1}},point::Union{R,AbstractArray{R,1}},integrals::Union{T,Array{T,1}},pos::S) where {S <: Integer, T <: AbstractFloat, R <: Number, N}

  # This function is only needed to facilitate compatibility with SolveDSGE

  brackets = ntuple(i -> bracket_nodes(x[i],point[i]),Val(N))
  w        = ntuple(i -> convert(R,convert(R,piecewise_linear_weight(x[i],point[i],brackets[i]))*integral_scale(integrals,i)),Val(N))

  deriv = cell_slope(y,x,brackets,w,pos)

  return deriv

end
