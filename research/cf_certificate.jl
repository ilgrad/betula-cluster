# The tight lower bound of the k-means cost of one cell from three levels of second-moment knowledge.
#
#   cost/n  >=  min over p in the simplex of  |wbar_p|^2 + BW^2(Sigma, B(p))            (Gelbrich)
#
# wbar_p = sum p_j w_j, B(p) = covariance of the centre mixture, w_j = c_j - mu.
#   spherical (trace only)   |wbar_p|^2 + (r - sqrt(tr B(p)))^2
#   diagonal                 |wbar_p|^2 + sum_l (sigma_l - sqrt(B_ll(p)))^2
#   full                     tr Sigma + a'p - 2 tr (Sigma^1/2 B(p) Sigma^1/2)^1/2
# Cells here are the Voronoi cells of the leaf means, so each cell's moments and its true cost are
# both computed from the same rows and the bound can be asserted cell by cell.
#
# The second engine for leg (d) of research/cf_boundary.py, on fits written by
# research/cf_certificate_export.py. Standard library only.
#
# usage: julia -t 8 --startup-file=no cf_certificate.jl <export dir>

using LinearAlgebra, Printf, Statistics

function readmeta(dir)
    s = read(joinpath(dir, "meta.json"), String)
    geti(key) = parse(Int, match(Regex("\"$key\": (\\d+)"), s).captures[1])
    (n = geti("n"), d = geti("d"), m = geti("m"), k = geti("k"),
     name = match(r"\"dataset\": \"([^\"]+)\"", s).captures[1])
end

function readmat(path, rows, cols)
    a = Vector{Float64}(undef, rows * cols)
    read!(path, a)
    permutedims(reshape(a, cols, rows))        # numpy is row-major
end
readvec(path, n) = (a = Vector{Float64}(undef, n); read!(path, a); a)

# squared distances between the rows of A and the rows of B
function sqdist(A, B)
    na = sum(abs2, A; dims = 2)
    nb = sum(abs2, B; dims = 2)
    D = na .+ nb' .- 2 .* (A * B')
    @. D = max(D, 0.0)
    D
end

# index of the nearest row of B for every row of A, in chunks (keeps the distance matrix small)
function nearest(A, B; chunk = 4096)
    n = size(A, 1)
    idx = Vector{Int}(undef, n)
    dmin = Vector{Float64}(undef, n)
    nb = vec(sum(abs2, B; dims = 2))
    for lo in 1:chunk:n
        hi = min(lo + chunk - 1, n)
        Ab = view(A, lo:hi, :)
        D = vec(sum(abs2, Ab; dims = 2)) .+ nb' .- 2 .* (Ab * B')
        for i in lo:hi
            row = view(D, i - lo + 1, :)
            j = argmin(row)
            idx[i] = j
            dmin[i] = max(row[j], 0.0)
        end
    end
    idx, dmin
end

# Exponentiated gradient on the simplex with backtracking. hg!(g, p) fills the gradient and returns
# the value. Returns (value, certified lower bound): for a convex h, differentiable at p,
# min h >= h(p) - (<g, p> - min_j g_j).
function simplex_min(hg!, p0::Vector{Float64}, scale::Float64; iters = 4000, tol = 1e-6)
    k = length(p0)
    p = copy(p0); q = similar(p); g = zeros(k); gn = zeros(k)
    val = hg!(g, p)
    lower = -Inf
    eta = 1.0 / max(maximum(g) - minimum(g), 1e-300)
    for _ in 1:iters
        gmin = minimum(g)
        gap = dot(g, p) - gmin
        isfinite(gap) && (lower = max(lower, val - gap))
        gap <= tol * scale && break
        moved = false
        for _ in 1:80
            @. q = p * exp(-eta * (g - gmin))
            q ./= sum(q)
            @. q = max(q, 1e-280)
            newval = hg!(gn, q)
            if isfinite(newval) && newval <= val + 1e-4 * (dot(g, q) - dot(g, p))
                p, q = q, p; g, gn = gn, g; val = newval
                eta *= 2.0
                moved = true
                break
            end
            eta /= 2.0
        end
        moved || break
    end
    (val, min(lower, val))
end

function cell_bounds(W::Matrix{Float64}, sig2::Vector{Float64}, Sh::Matrix{Float64}, trS::Float64, p0::Vector{Float64})
    k, d = size(W)
    a = vec(sum(abs2, W; dims = 2))
    G = W * W'
    r = sqrt(trS)
    W2 = W .^ 2
    sig = sqrt.(sig2)
    scale = trS + minimum(a)

    function h_sph!(g, p)
        q = G * p
        V = max(dot(a, p) - dot(p, q), 1e-300)
        @. g = a - (r / sqrt(V)) * (a - 2q)
        dot(p, q) + (r - sqrt(V))^2
    end

    mvec = zeros(d); Bl = zeros(d); c = zeros(d)
    function h_diag!(g, p)
        mul!(mvec, W', p)
        mul!(Bl, W2', p)
        val = 0.0
        @inbounds for l in 1:d
            b = max(Bl[l] - mvec[l]^2, 0.0)
            if sig[l] > 0 && b > 1e-300
                c[l] = sig[l] / sqrt(b)
            else
                c[l] = 0.0
            end
            val += mvec[l]^2 + (sig[l] - sqrt(b))^2
        end
        g .= W2 * (1 .- c) .+ 2 .* (W * (c .* mvec))
        val
    end

    function h_full!(g, p)
        Shp = Sh * p
        A = Symmetric(Sh * Diagonal(p) * Sh .- Shp * Shp')
        E = eigen(A)
        lmax = max(maximum(E.values), 0.0)
        thr = 1e-12 * lmax
        gval = 0.0
        inv = zeros(k)
        for i in 1:k
            if E.values[i] > thr && E.values[i] > 0
                s = sqrt(E.values[i]); gval += s; inv[i] = 1 / s
            end
        end
        R = Sh * (E.vectors * Diagonal(inv) * E.vectors') * Sh
        @. g = a - $diag(R) + 2 * $(R * p)
        trS + dot(a, p) - 2gval
    end

    sph = simplex_min(h_sph!, p0, scale)
    dia = simplex_min(h_diag!, p0, scale)
    ful = lmaxS(Sh) > 0 ? simplex_min(h_full!, p0, scale) : (minimum(a), minimum(a))
    (sph, dia, ful)
end
lmaxS(Sh) = maximum(abs, Sh)

function one_cell(X, C, rows, rowcost)
    k = size(C, 1)
    ni = length(rows)
    Xi = X[rows, :]
    mu = vec(mean(Xi; dims = 1))
    Z = Xi .- mu'
    sig2 = vec(sum(abs2, Z; dims = 1)) ./ ni
    trS = sum(sig2)
    W = C .- mu'
    Y = Z * W'                               # n_i x k
    E = eigen(Symmetric(Y' * Y ./ ni))
    Sh = E.vectors * Diagonal(sqrt.(max.(E.values, 0.0))) * E.vectors'
    a = vec(sum(abs2, W; dims = 2))
    cost = sum(view(rowcost, rows)) / ni
    upper = trS + minimum(a)
    trS <= 0 && return (Float64(ni), cost, upper, upper, upper, upper, upper, upper)
    p0 = fill(0.5 / k, k); p0[argmin(a)] += 0.5
    (sph, dia, ful) = cell_bounds(W, sig2, Matrix(Sh), trS, p0)
    (Float64(ni), cost, upper, sph[2], dia[2], ful[2], ful[1], dia[1])
end

function main(dir)
    meta = readmeta(dir)
    n, d, m, k = meta.n, meta.d, meta.m, meta.k
    X = readmat(joinpath(dir, "X.f64"), n, d)
    M = readmat(joinpath(dir, "M.f64"), m, d)
    C = readmat(joinpath(dir, "C.f64"), k, d)

    _, rowcost = nearest(X, C)
    phiX = sum(rowcost)
    cell, _ = nearest(X, M)
    members = [Int[] for _ in 1:m]
    for i in 1:n
        push!(members[cell[i]], i)
    end
    cells = [j for j in 1:m if !isempty(members[j])]
    nc = length(cells)

    res = Vector{NTuple{8, Float64}}(undef, nc)
    Threads.@threads for ci in 1:nc
        res[ci] = one_cell(X, C, members[cells[ci]], rowcost)
    end

    N = sum(x -> x[1], res)
    tot(f) = sum(x -> x[1] * f(x), res)
    total = tot(x -> x[2]); U = tot(x -> x[3])
    Ls = tot(x -> max(x[4], 0.0)); Ld = tot(x -> max(x[5], 0.0)); Lf = tot(x -> max(x[6], 0.0))
    Lf_it = tot(x -> x[7]); Ld_it = tot(x -> x[8])
    viol = count(x -> x[6] > x[2] * (1 + 1e-7) + 1e-9, res)
    viol_d = count(x -> x[5] > x[2] * (1 + 1e-7) + 1e-9, res)
    viol_s = count(x -> x[4] > x[2] * (1 + 1e-7) + 1e-9, res)
    order = count(x -> x[4] > x[5] + 1e-5 * x[3] || x[5] > x[6] + 1e-5 * x[3], res)
    straddle = sum(x -> x[1] * (x[3] - x[2] > 1e-9 * x[3]), res)
    @printf("%-8s n=%d d=%d cells=%d k=%d rows/cell=%.1f threads=%d\n", meta.name, n, d, nc, k, n / nc, Threads.nthreads())
    @printf("  Phi_X (rows)                 %.6e   (cell sum %.6e)\n", phiX, total)
    @printf("  U = Phi_Q + S                %.6e   U/Phi_X %.5f\n", U, U / phiX)
    @printf("  L spherical  (certified)     %.6e   L/Phi_X %.5f   L/U %.5f\n", Ls, Ls / phiX, Ls / U)
    @printf("  L diagonal   (certified)     %.6e   L/Phi_X %.5f   L/U %.5f   (iterate %.5f)\n", Ld, Ld / phiX, Ld / U, Ld_it / U)
    @printf("  L full       (certified)     %.6e   L/Phi_X %.5f   L/U %.5f   (iterate %.5f)\n", Lf, Lf / phiX, Lf / U, Lf_it / U)
    @printf("  mass in cells that straddle  %.4f\n", straddle / N)
    @printf("  cells where a bound exceeds the truth: sph %d  diag %d  full %d;  tier order broken in %d\n", viol_s, viol_d, viol, order)
    @assert abs(total - phiX) <= 1e-9 * phiX
    @assert viol == 0 && viol_d == 0 && viol_s == 0 "a certified bound exceeds the truth"
end

foreach(main, ARGS)
