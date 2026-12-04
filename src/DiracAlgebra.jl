# ------------------------------------------------------------------ #
#            sign from reordering two canonical Dirac strings          #
# ------------------------------------------------------------------ #

"""
    reorder_sign(x1, x2) -> ±1

Sign picked up when interleaving η(x1)η(x2) into fixed per-mode canonical
order, i.e. (-1)^(p2ᵀ ω p1 mod 2) using the contracted parity vectors
p = a ⊕ b (a mode carries a lone fermionic operator iff p=1; n_k and I both
have p=0). Computed in O(log n) instead of building the N×N matrix.

The suffix-inclusive parity (bit `k` = XOR of bits `k, k+2, ...`) is built
by the usual log-doubling, with the stride doubling from 2 instead of 1
because modes sit two bits apart. The loop runs to the full width of `TT`
rather than to `2n`: bits above the last occupied mode are zero and so
contribute nothing, which is what lets the mode count drop out of the
signature entirely.

Masking `p1`/`p2` with `AM` is load-bearing -- without it the odd-position
junk that `x >> 1` drags in survives into the final popcount.
"""
function reorder_sign(x1::TT, x2::TT) where {TT<:Integer}
    AM = alternatingmask(TT)
    p1 = xor(x1, x1 >> 1) & AM
    p2 = xor(x2, x2 >> 1) & AM
    return isodd(count_ones(p2 & _suffix_parity(p1))) ? -1 : 1
end

"""
    _suffix_parity(p) -> mask

Suffix-EXCLUSIVE parity of an even-bit-space parity vector `p`: bit `2(k-1)`
of the result is the XOR of the bits of `p` strictly beyond mode `k`. Built
by the usual log-doubling, with the stride doubling from 2 instead of 1
because modes sit two bits apart.

XOR-linear in `p`, which is what lets `FGateLookup` fold the two
`reorder_sign` masks of a table entry into one precomputed `sigmask`.
"""
function _suffix_parity(p::TT) where {TT<:Integer}
    suf_incl = p
    s = 2
    while s < 8 * sizeof(TT)
        suf_incl = xor(suf_incl, suf_incl >> s)
        s <<= 1
    end
    return xor(suf_incl, p)
end

# ------------------------------------------------------------------ #
#                         multiplication                              #
# ------------------------------------------------------------------ #

"""
    dmult(x1, x2) -> Vector{Tuple{Int,TT}}

Multiply two canonical Dirac string terms: η(x1) * η(x2). Returns a list of
(±1, term) pairs. More than one term appears only when some mode has f_k
(from x1) meeting f_k† (from x2): f_k f_k† = 1 - n_k, which branches the
result into two Dirac strings with coefficients +1 and -1. Returns an empty
list if the product vanishes identically.

The per-mode combination rules below are K-map-derived, verified against the
full single-mode truth table of {I, f, f†, n} x {I, f, f†, n} products.
They are applied in even-bit space, where the complement can be the plain
bitwise `~` rather than an explicit `xor(_, fullmask)`: every one of H, G, E
and F -- and each OR-branch of E and F individually -- is an AND-product
containing at least one uncomplemented even-bit-clean factor, so the odd-bit
and above-2n junk that `~` introduces is always masked back off. That is
also why the mode count `n` is not a parameter here.
"""
function dmult(x1::TT, x2::TT) where {TT<:Integer}
    AM = alternatingmask(TT)

    s = reorder_sign(x1, x2)

    A = x1 & AM
    B = (x1 >> 1) & AM
    C = x2 & AM
    D = (x2 >> 1) & AM

    H = (A & ~B & C) | (B & ~C & D)      # mode(s) where the product vanishes
    if H != 0
        return Tuple{Int,TT}[]
    end

    G = ~A & B & C & ~D                  # mode(s) producing f_k f_k† = 1 - n_k
    E = A | (~B & C)                     # resultant creation-bit mask
    F = (B & ~C) | D                     # resultant annihilation-bit mask

    if G == 0
        return [(s, E | (F << 1))]
    end

    baseE = E & ~G
    baseF = F & ~G

    results = Tuple{Int,TT}[]
    subset = G
    while true
        k = count_ones(subset)
        sign = isodd(k) ? -s : s          # each "n_k" branch contributes a factor -1
        push!(results, (sign, (baseE | subset) | ((baseF | subset) << 1)))
        subset == 0 && break
        subset = (subset - 1) & G          # standard submask-enumeration trick
    end
    return results
end

"""
    dmult(terms1, terms2) -> Vector{Tuple{ComplexF64,TT}}

Distribute multiplication over linear combinations of Dirac strings, given
as iterables of `(coeff, term)` pairs, combining like terms.
"""
dmult(terms1, terms2) =
    _combine((_scale(dmult(x1, x2), c1 * c2) for (c1, x1) in terms1 for (c2, x2) in terms2)...)

"""
    _pairtermtype(term_list) -> Type{<:Unsigned}

Term integer type of an iterable of `(coeff, term)` pairs. Used to give the
scratch `Dict`s a concrete key type -- the old code keyed them on the
abstract `DiracString`, which boxed every entry. Read statically off the
element type, so empty term lists work too. (Not `PropagationBase.termtype`,
which speaks `AbstractTermSum` -- an untyped method there would shadow the
abstract fallback, hence the private name.)
"""
function _pairtermtype(ts)
    E = eltype(ts)
    (E <: Tuple && fieldcount(E) == 2 && fieldtype(E, 2) <: Unsigned) || return UInt8
    return fieldtype(E, 2)
end

"Sum term lists (iterables of `(coeff, term)` pairs), combining like terms and dropping exact zeros."
function _combine(term_lists...)
    out = Dict{promote_type(map(_pairtermtype, term_lists)...),ComplexF64}()
    for terms in term_lists, (c, x) in terms
        out[x] = get(out, x, zero(ComplexF64)) + c
    end
    return [(c, x) for (x, c) in out if !iszero(c)]
end

"Scale a term list by `s`."
_scale(terms, s) = [(s * c, x) for (c, x) in terms]
