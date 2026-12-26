using PiecewiseLinearApprox
using Test

# The tests are deliberately grid-independent.  A multilinear interpolant reproduces a multilinear
# function exactly, so the error must be at rounding level whatever the grid; the test functions are
# asymmetric and the grids differ between dimensions, because a symmetric function on identical grids
# is invariant to permuting the interpolation weights and would hide ordering errors.  On smooth data
# the error must fall at the second-order rate.

f2(a,b)   = 1 + 2a + 3b + 4a*b
f3(a,b,c) = 1 + 2a + 3b + 5c + 7a*b + 11a*c + 13b*c + 17a*b*c

x1 = piecewise_linear_nodes(3,[1.0,0.0])
x2 = piecewise_linear_nodes(4,[2.0,0.0])
x3 = piecewise_linear_nodes(5,[3.0,0.0])

g2 = [f2(a,b) for a in x1, b in x2]
g3 = [f3(a,b,c) for a in x1, b in x2, c in x3]

function allocations(y,x,point,integrals,pos)

  piecewise_linear_evaluate(y,x,point)
  piecewise_linear_evaluate(y,x,point,integrals)
  piecewise_linear_derivative(y,x,point,pos)
  piecewise_linear_derivative(y,x,point,integrals,pos)

  a1 = @allocated piecewise_linear_evaluate(y,x,point)
  a2 = @allocated piecewise_linear_evaluate(y,x,point,integrals)
  a3 = @allocated piecewise_linear_derivative(y,x,point,pos)
  a4 = @allocated piecewise_linear_derivative(y,x,point,integrals,pos)

  return a1 + a2 + a3 + a4

end

@testset "PiecewiseLinearApprox.jl" begin

  @testset "nodes" begin
    for n = 2:9
      nd = piecewise_linear_nodes(n,[1.0,-1.0])
      sp = diff(nd)
      @test maximum(abs.(sp .- sp[1])) < 1e-12
      @test isapprox(nd[1],-1.0) && isapprox(nd[end],1.0)
    end
    @test piecewise_linear_nodes(5) == [-1.0,-0.5,0.0,0.5,1.0]
    @test piecewise_linear_nodes(1,[2.0,0.0]) == [1.0]
    @test linear_nodes(3,[1.0,0.0]) == piecewise_linear_nodes(3,[1.0,0.0])
    @test_throws ErrorException piecewise_linear_nodes(0)
  end

  @testset "one dimension" begin
    x = piecewise_linear_nodes(11,[1.0,-1.0])
    y = 2.0 .* x .+ 1.0
    @test isapprox(piecewise_linear_evaluate(y,x,0.3),2*0.3+1,atol = 1e-12)
    @test isapprox(piecewise_linear_evaluate(y,x,1.4),2*1.4+1,atol = 1e-12)   # linear extrapolation
    f = piecewise_linear_evaluate(y,x)
    @test f(0.3) == piecewise_linear_evaluate(y,x,0.3)
  end

  @testset "exact on multilinear functions" begin
    e2 = maximum(abs(piecewise_linear_evaluate(g2,(x1,x2),[a,b]) - f2(a,b))
                 for (a,b) in ((0.1,0.9),(0.25,1.4),(0.83,0.2),(0.4,1.75)))
    @test e2 < 1e-12
    e3 = maximum(abs(piecewise_linear_evaluate(g3,(x1,x2,x3),[a,b,c]) - f3(a,b,c))
                 for (a,b,c) in ((0.1,0.9,2.2),(0.7,1.6,0.4),(0.35,0.25,1.1)))
    @test e3 < 1e-12
    # extrapolation outside the grid is linear in each dimension
    @test abs(piecewise_linear_evaluate(g3,(x1,x2,x3),[1.2,-0.3,3.4]) - f3(1.2,-0.3,3.4)) < 1e-11
    # the grid as a vector of vectors, the closure, and the SolveDSGE signature
    p = [0.7,1.6,0.4]
    v = piecewise_linear_evaluate(g3,(x1,x2,x3),p)
    @test piecewise_linear_evaluate(g3,[x1,x2,x3],p) == v
    @test piecewise_linear_evaluate(g3,(x1,x2,x3))(p) == v
    @test piecewise_linear_evaluate(g3,(x1,x2,x3),p,ones(3)) == v
    @test_throws ErrorException piecewise_linear_evaluate(g3,(x1,x3,x2),p)
  end

  @testset "second-order convergence" begin
    # The error is measured at the cell midpoints, where a multilinear interpolant is least accurate;
    # the ratio per doubling converges on 4, so quadrupling the nodes cuts the error by about 16
    errs = Float64[]
    for n in (11,41,161)
      xa = piecewise_linear_nodes(n,[3.0,1.5])
      xb = piecewise_linear_nodes(n,[2.5,0.5])
      ga = log.(xa)*log.(xb)'
      ma = [(xa[i]+xa[i+1])/2 for i = 1:n-1]
      mb = [(xb[j]+xb[j+1])/2 for j = 1:n-1]
      push!(errs,maximum(abs(piecewise_linear_evaluate(ga,(xa,xb),[a,b]) - log(a)*log(b)) for a in ma, b in mb))
    end
    @test errs[1]/errs[2] > 10
    @test errs[2]/errs[3] > 10
  end

  @testset "derivatives" begin
    xd = piecewise_linear_nodes(21,[1.0,0.0])
    yd = [3a + 5b for a in xd, b in xd]
    @test isapprox(piecewise_linear_derivative(yd,(xd,xd),[0.42,0.31],1),3.0,atol = 1e-10)
    @test isapprox(piecewise_linear_derivative(yd,(xd,xd),[0.42,0.31],2),5.0,atol = 1e-10)
    @test isapprox(piecewise_linear_derivative(yd,(xd,xd),[0.99,1.3],1),3.0,atol = 1e-10)   # last cell, extrapolated
    @test isapprox(piecewise_linear_derivative(yd,(xd,xd),[0.42,0.31],ones(2),2),5.0,atol = 1e-10)
    # on a trilinear function the derivative is the slope of the interpolant within the cell
    p  = [0.35,0.25,1.1]
    df = (f3(p[1],p[2],p[3]+1e-6) - f3(p[1],p[2],p[3]-1e-6))/2e-6
    @test isapprox(piecewise_linear_derivative(g3,(x1,x2,x3),p,3),df,atol = 1e-6)
  end

  @testset "grid_reshape" begin
    y1 = piecewise_linear_nodes(7,[1.0,0.0])
    y2 = piecewise_linear_nodes(3,[2.0,0.0])
    y3 = piecewise_linear_nodes(9,[3.0,0.0])
    gr = PiecewiseLinearApprox.grid_reshape(g3,(y1,y2,y3))
    @test size(gr) == (7,3,9)
    @test maximum(abs(gr[i,j,k] - f3(y1[i],y2[j],y3[k])) for i in eachindex(y1), j in eachindex(y2), k in eachindex(y3)) < 1e-12
    # it equals evaluating the interpolant at each new node
    @test all(gr[i,j,k] == piecewise_linear_evaluate(g3,(x1,x2,x3),[y1[i],y2[j],y3[k]]) for i in eachindex(y1), j in eachindex(y2), k in eachindex(y3))
  end

  @testset "no allocations" begin
    xd = piecewise_linear_nodes(21,[1.0,0.0])
    yd = [3a + 5b for a in xd, b in xd]
    @test allocations(yd,(xd,xd),[0.42,0.31],ones(2),2) == 0
    @test allocations(g3,(x1,x2,x3),[0.35,0.25,1.1],ones(3),3) == 0
    @test allocations(g3,[x1,x2,x3],[0.35,0.25,1.1],ones(3),1) == 0
  end

end
