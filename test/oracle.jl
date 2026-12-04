# Dense Jordan-Wigner reference: f_k, f_k† on N modes as 2^N x 2^N matrices on the
# occupation basis (bit k-1 of the index = mode k occupied). Test-only.

occ(index::Int, k::Int) = (index >> (k - 1)) & 1
jw_sign(index::Int, k::Int) = isodd(sum(occ(index, j) for j in 1:k-1; init=0)) ? -1 : 1

function fdag_matrix(N::Int, k::Int)
    M = zeros(Float64, 2^N, 2^N)
    for idx in 0:(2^N-1)
        occ(idx, k) == 0 && (M[(idx|(1 << (k - 1)))+1, idx+1] = jw_sign(idx, k))
    end
    return M
end

f_matrix(N::Int, k::Int) = Matrix(transpose(fdag_matrix(N, k)))
n_matrix(N::Int, k::Int) = fdag_matrix(N, k) * f_matrix(N, k)

"η(x) = ∏_k (f_k†)^{a_k} (f_k)^{b_k} in canonical mode order."
function eta_matrix(N::Int, x::Integer)
    M = Matrix{Float64}(I, 2^N, 2^N)
    for k in 1:N
        a, b = localstate(x, k)
        a == 1 && (M = M * fdag_matrix(N, k))
        b == 1 && (M = M * f_matrix(N, k))
    end
    return M
end

dense(N::Int, O) = sum(c .* eta_matrix(N, x) for (x, c) in O)

"The generator G of each gate kind, so that the gate is exp(iθG) (see `FGateLookup`)."
function generator(N::Int, kind::Symbol, s)
    fd(k) = fdag_matrix(N, k)
    f(k) = f_matrix(N, k)
    hop(i, j) = fd(i) * f(j) + fd(j) * f(i)
    kind === :hopping && return hop(s...)
    kind === :density && return n_matrix(N, s[1])
    kind === :densitydensity && return n_matrix(N, s[1]) * n_matrix(N, s[2])
    kind === :givens && return -1im * (fd(s[1]) * f(s[2]) - fd(s[2]) * f(s[1]))
    kind === :densityhopping && return -n_matrix(N, s[1]) * hop(s[2], s[3])
    if kind === :nondiagonal
        p, q, r, t = s
        return fd(p) * fd(q) * f(r) * f(t) + fd(t) * fd(r) * f(q) * f(p)
    end
    error("unknown kind $kind")
end

"Heisenberg picture: conjugate by the chronologically last gate first."
function evolve(N::Int, gates, M)
    for g in reverse(gates)
        U = exp(1im * g.theta * generator(N, g.kind, g.sites))
        M = U * M * U'
    end
    return M
end
