"""
Canonical-ordered Dirac (fermionic) strings and the `DiracSum` container;
the multiplication kernels (`reorder_sign`, `dmult`) live in
`DiracAlgebra.jl`.

This implements the "Canonical Ordering" scheme (Sec. 5.2 of the reference
notes on Dirac Propagation): a string on `n` fermionic modes is written in
the FIXED site order

    η(v) = ∏_{k=1}^{n} (f_k†)^{a_k} (f_k)^{b_k}

so every mode carries exactly 2 bits (a_k, b_k):

    (0,0) -> I        (nothing at mode k)
    (1,0) -> f_k†
    (0,1) -> f_k
    (1,1) -> n_k = f_k† f_k

The combination f_k f_k† is never stored: whenever a multiplication produces
it, it is immediately rewritten as 1 - f_k† f_k, branching the Dirac string
into two canonically-encodable terms with coefficients +1 and -1
respectively.

# Encoding

Those 2 bits per mode are packed INTERLEAVED into a single unsigned integer
(the "term"):

    bit 2(k-1)     = a_k   (f_k† present)
    bit 2(k-1) + 1 = b_k   (f_k  present)

This is exactly `PauliPropagation`'s 2-bits-per-qubit `PauliString` packing
and matches the index convention of `src/FermionicDataTypes.jl` (index
`2k-1` -> f†, `2k` -> f). A single integer term is what lets a Dirac string
key the `Dict` storage of a term-sum container, the way `PauliSum` and
`MajoranaSum` do in `SparqleSim`.

Most bit manipulation happens in "even-bit space": given a term `x`,

    AM = alternatingmask(TT)      # 0b...0101
    A  = x & AM                   # the a-bits, at positions 2(k-1)
    B  = (x >> 1) & AM            # the b-bits, moved to positions 2(k-1)

so `A` and `B` are directly comparable mode-by-mode, and a result is
reassembled as `x = E | (F << 1)`.

# Layering

Every operation is defined on the raw integer term FIRST; the `DiracString`
methods are one-line unwrappers. Hot loops (gate application, table
construction) use the integer API exclusively and never build a
`DiracString`. This mirrors `PauliAlgebra`/`MajoranaAlgebra` in `SparqleSim`.
The integer type for `nfermions` modes comes from `PauliPropagation`'s
`getinttype` (2 bits per unit there too, so it is a drop-in), which hands
back an `NTupleInteger` of 64-bit limbs beyond 128 bits. That type has the
bit operations but NOT `÷`, `*` or `rem`, so nothing below may do arithmetic
on a term.
"""

"""
    alternatingmask(TT) -> TT

The `0b...010101` mask selecting the a-bits (creation bits, even positions).
`alternatingmask(TT) << 1` correspondingly selects the b-bits.

A Type-argument method added to `PauliPropagation.alternatingmask`, whose
own methods take a Pauli-string *value* and constant-fold for every term
type `getinttype` returns, the limb-tuple ones included.
"""
alternatingmask(::Type{TT}) where {TT<:Unsigned} = alternatingmask(zero(TT))

# ------------------------------------------------------------------ #
#                    integer kernels: construction                    #
# ------------------------------------------------------------------ #

"""
    sitemask(TT, modes) -> TT

Term-space mask with BOTH bits set for every mode in `modes` (1-based).
The single shared replacement for the five hand-rolled copies of this loop
that used to live in `remainder`, `fock_expectation`, `sstate` and
`spin_mask`.
"""
function sitemask(::Type{TT}, modes) where {TT<:Integer}
    m = zero(TT)
    for k in modes
        m |= TT(3) << (2 * (k - 1))
    end
    return m
end

"`f_k†` on `nf` modes, as a term."
creation(nf::Integer, k::Integer) = getinttype(nf)(1) << (2 * (k - 1))
"`f_k` on `nf` modes, as a term."
annihilation(nf::Integer, k::Integer) = getinttype(nf)(2) << (2 * (k - 1))
"`n_k = f_k† f_k` on `nf` modes, as a term."
numberop(nf::Integer, k::Integer) = getinttype(nf)(3) << (2 * (k - 1))

# ------------------------------------------------------------------ #
#                     integer kernels: inspection                     #
# ------------------------------------------------------------------ #

"""
    localstate(x, slot) -> (a, b)

The `(a,b)` pair of term `x` at mode `slot`, i.e. which of
`I`/`f†`/`f`/`n` sits there. Used to key the BCH lookup tables.
"""
localstate(x::Integer, slot::Integer) =
    (Int((x >> (2 * slot - 2)) & 1), Int((x >> (2 * slot - 1)) & 1))

"""
    diracweight(x, alt_mask) -> Int

Number of modes containing f_k (whether alone, or as part of n_k=f_k†f_k)
in the Dirac string -- i.e. the number of set annihilation bits. Matches the
reference notes' definition ("the number of single sites containing f_k†f_k
or f_k") exactly: a bare f_k† contributes 0. This is the definition under
which weight is provably non-decreasing under Heisenberg conjugation by any
of the elementary unitaries (verified exhaustively in
FermionicPropagation's test_weight_monotonicity.jl) -- counting bare-f_k† modes too does NOT have
that property.
"""
function diracweight(x::TT, alt_mask::TT) where {TT<:Integer}
    return count_ones(x & (alt_mask << 1))
end

"""
    weight(x, mask) -> Int

Weight restricted to a subset of modes, `mask` being a TERM-SPACE mask (2
bits per mode, e.g. from `sitemask`). Lets a conserved quantum number's own
sector -- e.g. the spin-up or spin-down particle number in a spin-conserving
circuit -- be tracked (and truncated on) separately from the total weight.
Whether this is a SOUND truncation depends on the gate kind and how the mask
splits its touched modes; see FermionicPropagation's `test_spin_weight_monotonicity.jl` for exactly
which combinations are safe.
"""
diracweight(x::TT, alt_mask::TT, mask::Integer) where {TT<:Integer} =
    count_ones((x & (alt_mask << 1)) & mask)

"""
    isdiagonal(x) -> Bool

Whether every mode of `x` is `I` or `n_k`, i.e. `a == b` mode-by-mode. A
lone `f_k`/`f_k†` anywhere makes the string off-diagonal in the Fock basis.
"""
isdiagonal(x::TT) where {TT<:Integer} = (xor(x, x >> 1) & alternatingmask(TT)) == 0

# ------------------------------------------------------------------ #
#                    embedding onto a mode subset                      #
# ------------------------------------------------------------------ #

"""
    embed(w, modes, nf) -> term

Place the local term `w` (living on `length(modes)` slots) onto an
`nf`-mode string, mapping local slot `i` to mode `modes[i]`. All other modes
are identity.
"""
function embed(w::Integer, modes, nf::Integer)
    TT = getinttype(nf)
    # PP's scatter: set the 2-bit value at each of `modes` from the packed `w`
    return setpauli(zero(TT), TT(w), modes)
end

# ------------------------------------------------------------------ #
#                    DiracString: the thin wrapper                    #
# ------------------------------------------------------------------ #

"""
    DiracString{TT}

Canonical Dirac (fermionic) string on `nfermions` modes, carrying a single
interleaved term (see the module docstring for the bit layout). Shaped like
`MajoranaString` in `SparqleSim`: no coefficient -- coefficients live in
`DiracSum`.

This is a convenience wrapper for construction and display; the hot paths
use the integer kernels directly and never allocate one of these.
"""
struct DiracString{TT<:Integer}
    nfermions::Int
    term::TT
    # explicit inner constructor: this SUPPRESSES Julia's automatically
    # generated outer constructor `DiracString(nf, term::T) where T`, which
    # would otherwise infer TT from the literal type of `term` (e.g. TT=Int64
    # for `DiracString(n, 0)`) and silently shadow the smart
    # `getinttype(nf)`-based outer constructor below.
    function DiracString{TT}(nfermions::Integer, term::Integer) where {TT<:Integer}
        return new{TT}(Int(nfermions), TT(term))
    end
end

"""
    DiracString(nf, term)

Wrap an already-interleaved `term`, picking the smallest unsigned type that
can hold `nf` modes regardless of what integer type `term` happens to be.
"""
DiracString(nf::Integer, term::Integer) = DiracString{getinttype(nf)}(nf, term)

function Base.show(io::IO, v::DiracString)
    if v.term == 0
        print(io, "I")
        return
    end
    parts = String[]
    for k in 1:v.nfermions
        ab = localstate(v.term, k)
        ab == (1, 1) && push!(parts, "n_$k")
        ab == (1, 0) && push!(parts, "f_$(k)^dag")
        ab == (0, 1) && push!(parts, "f_$k")
    end
    print(io, join(parts, " "))
end

# ------------------------------------------------------------------ #
#                    DiracSum: the term container                     #
# ------------------------------------------------------------------ #

"""
    AbstractDiracSum <: PropagationBase.AbstractTermSum

Supertype of Dirac term sums. Methods that never touch the storage directly
(`nsites`, `nfermions`, `is_spinful`) dispatch on this, mirroring
`AbstractMajoranaSum`.
"""
abstract type AbstractDiracSum <: PropagationBase.AbstractTermSum end

"""
    DiracSum{TT,CT}

A linear combination of canonical Dirac strings: `Dict`-backed storage from
interleaved integer terms to coefficients. Used to BUILD an observable
(`add!`); propagate it as a `VectorDiracSum` or `MultiDiracSum`.

Mirrors `MajoranaSum` field-for-field, including the `nsites`/`nfermions`
split -- `nsites` counts PHYSICAL sites, `nfermions` counts fermionic MODES
and is `2 * nsites` when `is_spinful`. The mode count is what every
string-level function here talks in.

Everything Dict-shaped (`terms`, `coefficients`, `getcoeff`, `add!`,
`set!`, `mult!`, `length`, `iterate`, `empty!`, `copy!`, `norm`, the
out-of-place algebra, ...) comes from `PropagationBase`'s `DictStorage`
generics via the `storage` accessor below -- nothing is defined here that
the trait supplies.
"""
struct DiracSum{TT<:Integer,CT} <: AbstractDiracSum
    nsites::Int
    is_spinful::Bool
    terms::Dict{TT,CT}
end

PropagationBase.storage(ds::DiracSum) = ds.terms
PropagationBase.nsites(ds::AbstractDiracSum) = ds.nsites

"""
    DiracSum(CT, nsites, is_spinful=false)

Empty `DiracSum` on `nsites` sites with coefficient type `CT`.
"""
function DiracSum(::Type{CT}, nsites::Integer, is_spinful::Bool=false) where {CT}
    nf = is_spinful ? 2 * nsites : nsites
    return DiracSum(Int(nsites), is_spinful, Dict{getinttype(nf),CT}())
end

is_spinful(ds::AbstractDiracSum) = ds.is_spinful
nfermions(ds::AbstractDiracSum) = is_spinful(ds) ? 2 * nsites(ds) : nsites(ds)

"""
    dstate(v::DiracString, coeff=1; is_spinful=false) -> DiracSum

Single-term `DiracSum` holding `v` with the given coefficient. `v` knows its
MODE count, so `nsites` is derived from `is_spinful`.
"""
function dstate(v::DiracString, coeff::Number=1; is_spinful::Bool=false)
    ns = is_spinful ? v.nfermions ÷ 2 : v.nfermions
    ds = DiracSum(ComplexF64, ns, is_spinful)
    add!(ds, v.term, ComplexF64(coeff))
    return ds
end

function Base.show(io::IO, ds::AbstractDiracSum)
    max_display = 20
    print(io, "$(nameof(typeof(ds))) on $(nsites(ds)) sites ($(nfermions(ds)) modes) with $(length(ds)) terms:")
    for (i, (x, c)) in enumerate(ds)
        if i > max_display
            print(io, "\n    ...")
            break
        end
        print(io, "\n    $(c) * ", DiracString(nfermions(ds), x))
    end
end
