"""
    FGateLookup(kind::Symbol, sites, theta::Real;
                spin_weight=false, up_mask=nothing, dn_mask=nothing) <: StaticGate

Elementary fermionic gate `exp(i*theta*H)` acting on `sites`, with `kind ∈
(:hopping, :density, :densitydensity, :nondiagonal, :densityhopping, :givens)`, as a
`PropagationBase.StaticGate`: the angle is baked into a precomputed
`DiracTransferMap` (the Heisenberg action `U† η U` on local strings) at construction
time (analogous to `FermionicRotationLookup` on MajoranaPropagation's
`gate_lookups` branch), so circuits of these run through PP's generic
`propagate!` loop (`applymergetruncate!`: apply -> `merge!` -> `truncate!`
per gate) with no parameters.

Two-site gates store their sites sorted, since the corresponding
generators (`f_i†f_j+f_j†f_i`, `n_i n_j`) are symmetric under `i <-> j`.
`:nondiagonal` gates act on 4 sites `(p,q,r,s)` with generator
`f_p†f_q†f_rf_s + h.c.` (eqs. 132-140) -- these are NOT symmetric under
arbitrary permutation (p,q is the "create" pair, r,s the "destroy" pair,
each pair itself symmetric up to a sign), so the given order determines
the roles; only site-count and distinctness are validated.

Distinctness matters beyond bookkeeping: eqs. 132-140 are derived from
commutators that rely on {f_a,f_b}=0 between the four DISTINCT modes at
every step (e.g. the proof of eq. 133 uses {f_p,f_p†}=1 while treating
f_p as anticommuting with f_q†,f_r†,f_s individually). If any two of
p,q,r,s coincide that assumption fails and the formulas no longer describe
the generator at all -- e.g. at p=s,q=r the true generator collapses to
`2 n_p n_q` (verified against exact diagonalization; double the
`:densitydensity` generator's coefficient, and via entirely different
algebra), at p=r,q=s it collapses to `-2 n_p n_q`, at p=q or r=s it is
identically 0 (Pauli exclusion kills both terms), and at p=r or q=s alone
it becomes a density-dressed hopping term. None of these are covered by
`build_lookup_table(:nondiagonal, ...)`, so the constructor rejects any
repeated site outright rather than silently building a table for the wrong
operator.

`:densityhopping` gates act on 3 sites `(p,i,j)` with generator
`-n_p·(f_i†f_j+f_j†f_i)` -- the controlled-hopping term that :nondiagonal's
degenerate p=r (or q=s) limit collapses to. The derivation (`U = (1-n_p) +
n_p·U_hop(-θ)`, i.e. identity when site p is empty, ordinary hopping on
i,j when p is occupied) relies on `n_p` commuting with the hopping
generator, which requires p distinct from BOTH i and j (if p=i, e.g.,
`n_i` does not even commute with `f_i†f_j+f_j†f_i`: direct computation
gives `n_i·f_i†f_j = f_i†f_j` but `f_i†f_j·n_i = 0`). `i,j` themselves are
interchangeable (the generator is symmetric under `i<->j`), but `p` is a
distinguished role, so only `i,j` get sorted; `p`'s position is preserved.

`:givens` gates act on 2 sites `(i,j)` as the REAL Givens rotation
`exp(θ (f_i†f_j - f_j†f_i))` (so `H = -i(f_i†f_j - f_j†f_i)`). Unlike
`:hopping` the generator is antisymmetric in its sites, so the given order is
kept as the roles and `(j,i)` at `theta` is `(i,j)` at `-theta`: the table is
built on the sorted sites with the sign of `theta` flipped when the roles are
reversed, while the stored `theta` stays the caller's.

`spin_weight`/`up_mask`/`dn_mask` are forwarded to the `DiracTransferMap`
constructor: with `spin_weight=true` the table also carries per-species local
weights for the given masks, which is what lets `applytoall!` fuse the
`max_weight_up`/`max_weight_dn` truncations into the branch walk. Without it
those cutoffs are refused on the vector backend (see `applytoall!`).

Fields
- `tmap`: the transfer map, with output terms already embedded onto the
  gate's actual sites (integer type sized by `maximum(sites)`; converted up
  to the observable's type at apply time -- zero-extension is exact). Every
  column has its diagonal entry (output == input) FIRST, see `_diagfirst!`.
- `sites`: the touched sites in extraction order (ascending for
  `:nondiagonal`/`:densityhopping`/`:givens`, as validated/sorted otherwise).
- `mask`: `sitemask(TT, sites)`, clearing the touched sites.
- `kind`, `theta`: gate metadata.
"""
struct FGateLookup{TT<:Integer} <: StaticGate
    tmap::DiracTransferMap{TT}
    sites::Vector{Int}
    mask::TT
    kind::Symbol
    theta::Float64
end

function FGateLookup(kind::Symbol, sites, theta::Real;
    spin_weight::Bool=false, up_mask=nothing, dn_mask=nothing)
    s = collect(Int, sites)
    if kind === :density
        length(s) == 1 || throw(ArgumentError(":density gate needs exactly 1 site"))
    elseif kind === :hopping || kind === :densitydensity
        length(s) == 2 || throw(ArgumentError("$(kind) gate needs exactly 2 sites"))
        s[1] == s[2] && throw(ArgumentError("$(kind) gate needs two distinct sites"))
        sort!(s)
    elseif kind === :nondiagonal
        length(s) == 4 || throw(ArgumentError(":nondiagonal gate needs exactly 4 sites (p,q,r,s)"))
        length(unique(s)) == 4 || throw(ArgumentError(
            ":nondiagonal gate needs 4 DISTINCT sites -- eqs. 132-140 are derived assuming p,q,r,s " *
            "are pairwise distinct fermion modes, and give the wrong operator (or aren't even the right " *
            "generator) if any two coincide, e.g. p=s,q=r collapses the true generator to 2*n_p*n_q, " *
            "not what these formulas compute; use :densitydensity directly for that case instead"))
    elseif kind === :densityhopping
        length(s) == 3 || throw(ArgumentError(":densityhopping gate needs exactly 3 sites (p,i,j): control, hop-i, hop-j"))
        length(unique(s)) == 3 || throw(ArgumentError(
            ":densityhopping gate needs 3 DISTINCT sites -- the control site must differ from BOTH " *
            "hop sites for n_p to commute with the hopping generator (the property the derivation relies " *
            "on); e.g. p=i makes n_p fail to even commute with f_i†f_j+f_j†f_i"))
        s[2], s[3] = minmax(s[2], s[3])   # i,j interchangeable; p (s[1]) keeps its distinguished position
    elseif kind === :givens
        length(s) == 2 || throw(ArgumentError(":givens gate needs exactly 2 sites (i,j)"))
        s[1] == s[2] && throw(ArgumentError(":givens gate needs two distinct sites"))
        # NOT sorted here: f_i†f_j - f_j†f_i is antisymmetric, the order is the role
    else
        throw(ArgumentError("unknown gate kind $kind; expected :hopping, :density, :densitydensity, :nondiagonal, :densityhopping or :givens"))
    end

    # the role-carrying kinds: sort the sites for the table's local-slot convention,
    # and hand the table builder where each role landed
    if kind === :nondiagonal
        s, perm = _roleperm(s)
        columns = _transfer_columns(kind, theta, s; perm=perm)
    elseif kind === :densityhopping
        s, perm3 = _roleperm(s)
        columns = _transfer_columns(kind, theta, s; perm3=perm3)
    elseif kind === :givens
        s, perm2 = _roleperm(s)
        columns = _transfer_columns(kind, perm2 == (1, 2) ? theta : -theta, s)
    else
        columns = _transfer_columns(kind, theta, s)
    end
    TT = getinttype(maximum(s))
    return FGateLookup(DiracTransferMap(columns; spin_weight, up_mask, dn_mask),
        s, sitemask(TT, s), kind, Float64(theta))
end
FGateLookup(kind::Symbol, site::Integer, theta::Real; kwargs...) = FGateLookup(kind, (site,), theta; kwargs...)

"""
    _roleperm(sites::Vector{Int}) -> (sorted_sites, perm)

Return the (distinct) sites sorted ascending (the local-slot convention
used by the lookup table) and `perm`: which sorted slot each role lands on
-- e.g. `(slot_p,slot_q,slot_r,slot_s)` for a `:nondiagonal` gate's roles
`(p,q,r,s) = sites`, or `(slot_p,slot_i,slot_j)` for `:densityhopping`.
"""
_roleperm(sites::Vector{Int}) = (sort(sites), Tuple(invperm(sortperm(sites))))

Base.show(io::IO, g::FGateLookup) =
    print(io, "FGateLookup(:$(g.kind), sites=$(g.sites), theta=$(g.theta), $(g.tmap))")

"""
Column index of term `x` in a map over `sites`: `restrict` without the
local-type detour -- `restrict`'s `getinttype(length(modes))` is a runtime
`Type` computation (dynamic dispatch per term), and the column index is
only ever consumed as an `Int` anyway.
"""
function _column(x::Integer, sites)
    s = 0
    for (i, k) in enumerate(sites)
        s |= _sitebits(x, k) << (2i - 2)
    end
    return s
end

# the two bits of site k as an Int, read off the ONE machine word that holds them: a shift of a
# multi-limb term by a runtime amount costs ~10 ops per limb, this costs two
@inline _sitebits(x::Integer, k::Int) = (b = 2k - 2; Int((PropagationBase._wordat(x, b) >> (b & 63)) & 3))

"""
`xor(x, x >> 1) & AM`, the parity vector `compute_unpaired` counts: on a multi-limb term limb by
limb, with no carry between limbs -- bit 63 of every limb is a b-bit, which `AM` clears anyway.
"""
@inline _parityvec(x::T, AM::T) where {T<:Integer} = xor(x, x >> 1) & AM
@inline _parityvec(x::NTupleInteger{N}, AM::NTupleInteger{N}) where {N} =
    NTupleInteger{N}(ntuple(k -> xor(x.limbs[k], x.limbs[k] >> 1) & AM.limbs[k], Val(N)))

"""
    _arunable(g::FGateLookup) -> Bool

Whether `lookupsortedtailmerge!`'s A-run sort can take this gate: its structural
argument needs the sites to span exactly `k` consecutive modes, or to be a pair
(for which the middle-bits variant covers any gap). Everything else falls all
the way back to the generic comparison `merge!`.
"""
function _arunable(g::FGateLookup)
    s_lo, s_hi = extrema(g.sites)
    k = length(g.sites)
    return s_hi - s_lo == k - 1 || k == 2
end

"""
    _usexorbranch(g::FGateLookup) -> Bool

Whether this gate's tail is written branch-major and sorted by
`_xorbranchmerge!`. Decided once here and read at both ends -- `applytoall!` for
the layout, `lookupsortedtailmerge!` for the sort -- because the two layouts
cannot be mixed.

The block sorts are comparison-free, but folding the blocks back together costs
about `ceil(log2 nblocks)` merge passes over the whole tail, and that is what
loses to the A-run counting sort as `D` grows. Measured on one circuit (N=16,
`max_weight` 7, 14 threads), varying only the cap:

    sites spanning k modes (A-run available), 44.3M terms
      blocks <= 3   (hopping, densitydensity only)      11.09 s
      blocks <= 11  (+ densityhopping)                  11.60 s   +4.6%
      blocks <= 25  (+ nondiagonal)                     12.65 s  +14.0%

So `_MAX_BRANCH_BLOCKS`. But the A-run sort only takes `_arunable` gates, and
against the generic merge the fold wins at every block count -- same circuit,
same kinds, sites merely spread out so that guard fails, 65.0M terms:

      cap 4, big kinds on generic merge!                29.61 s
      cap 32, big kinds on the XOR path                 20.52 s  -30.7%

which is why the cap applies only where there is an A-run path to lose to.
"""
function _usexorbranch(g::FGateLookup)
    g.tmap.xorsortable || return false
    return nbranches(g.tmap) <= _MAX_BRANCH_BLOCKS || !_arunable(g)
end

"""
Everything `_branchwalk!` needs besides the arrays and the range, built ONCE per gate
from the cutoff keywords and splatted into both passes -- and into every zone of a
multi sum, which is why it is not inlined in `applytoall!`: the count pass and the
write pass (and all zones) must agree on the cutoffs to the bit.
"""
function _walkargs(g::FGateLookup, ::Type{TTx}; max_weight::Real=Inf, max_unpaired::Real=Inf,
    max_weight_up::Real=Inf, max_weight_dn::Real=Inf, up_mask=nothing, dn_mask=nothing,
    kwargs...) where {TTx}
    mask = TTx(g.mask)
    # from TTx, never from the gate: FGateLookup's own TT is getinttype(maximum(sites)),
    # often narrower, and a widened narrow alternating mask has every high mode's bit clear
    AM = alternatingmask(TTx)
    bmask = AM << 1
    spec = _specsetup(g.tmap, TTx, bmask, max_weight_up, max_weight_dn, up_mask, dn_mask)
    fused_weight = max_weight < Inf || max_unpaired < Inf || spec !== nothing
    # both counts are integers, so `> cutoff` and `> floor(cutoff)` agree
    wmax = max_weight < Inf ? floor(Int, max_weight) : typemax(Int)
    umax = max_unpaired < Inf ? floor(Int, max_unpaired) : typemax(Int)
    fwval = fused_weight ? Val(true) : Val(false)
    # the entries widened to the observable's type ONCE, not twice per branch in the walk
    entries = [(TTx(w), TTx(sm), c) for (w, sm, c) in g.tmap.entries]
    return (; mask, AM, bmask, wmax, umax, spec, fwval, entries)
end

"""
Vector-cache `applytoall!`: the two-pass in-place kernel of
`PauliPropagation`/`MajoranaPropagation`'s vector rotations, with exact
per-task fan-out. Both passes are `_branchwalk!` over the SAME task partition --
the first counting the branches each task will append, the second appending them
at the task's own offset past the end. The original slot keeps its term (the
column's diagonal entry comes first, a `_diagfirst!` build invariant, so only its
coefficient is rewritten), which means the sorted prefix from the previous
`merge!` stays valid and the merge that follows can tail-merge just the appended
block. The generic `applytoall!` must not run on array storage (its
`add!`/`empty!` break the cache capacity invariant), hence the override.

Offsets are PER TASK, following PP's fused rotations: the alternative, one count
per term, needs an `indices` array written in pass 1, a serial cumsum over it,
and a read back in pass 2 -- all of which buys nothing here, because tasks are
contiguous ascending ranges walked in order, so a per-task block start already
places every branch after its parent's predecessors. `flags`/`indices` go
untouched (still scratch for the merge that follows); pass 2 re-derives support
from the `x` it already holds.

WHERE those offsets sit is what the returned `bounds` is about. When
`_usexorbranch(g)` the offsets run BRANCH-major and
task-minor, so the tail comes out as one contiguous block per `d ∈ D \\ {0}`,
each block holding `parent ⊻ d` in ascending parent order -- exactly
`PauliPropagation`'s XOR-tail precondition, which is what
`lookupsortedtailmerge!` then exploits. Otherwise there is a single block and
the tail stays parent-major, for that function's A-run path. Returns the block
boundaries relative to the tail start (`bounds[b]:bounds[b+1]-1`, 1-based), or
`nothing` on an empty sum.

Given `max_weight`/`max_unpaired`/`max_weight_up`/`max_weight_dn` both passes
take `_branchwalk!`'s fused form and drop an over-cutoff branch instead of
counting or writing it, so the tail, the `resize!`, the sort and the merge all
shrink together. The cutoffs are settled here and NOT retested after the merge
-- see `applymergetruncate!` for why that is sound, and why `min_abs_coeff`
cannot soundly join them. The species cutoffs' per-entry counts are baked into
the tmap at construction (`spin_weight=true`); `_specsetup` refuses them on a
table built without, and checks the runtime masks against the baked-in ones.
"""
function PropagationBase.applytoall!(g::FGateLookup, c::VectorDiracPropagationCache;
    thread::Bool=true, kwargs...)
    n_old = activesize(c)
    n_old == 0 && return nothing

    walk = _walkargs(g, eltype(storage(mainsum(c))[1]); kwargs...)

    # one block per branch when the tail is to be xor-sorted, one block overall otherwise
    branchmajor = _usexorbranch(g)
    bmval = branchmajor ? Val(true) : Val(false)
    nb = branchmajor ? nbranches(g.tmap) : 1

    partitioner, ntasks = PropagationBase._preparetasks(n_old, thread)
    counts = Matrix{Int}(undef, nb, ntasks)

    # count pass: no writes, so the arrays may still move under the resize! below
    let terms = storage(mainsum(c))[1], coeffs = storage(mainsum(c))[2]
        PropagationBase._eachtask(ntasks) do t
            r = partitioner[t]
            cursors = zeros(Int, nb)
            _branchwalk!(terms, coeffs, terms, coeffs, g.tmap, g.sites, walk,
                cursors, first(r), last(r), Val(false), bmval)
            counts[:, t] = cursors
        end
    end

    # exclusive prefix, block-major / task-minor (the shape `_parsortarun!` already uses):
    # counts[b,t] becomes ONE LESS than block (b,t)'s first write position, which is what
    # the write pass's pre-incrementing cursors want
    acc = n_old
    @inbounds for b in 1:nb, t in 1:ntasks
        counts[b, t], acc = acc, acc + counts[b, t]
    end
    n_new = acc

    bounds = Vector{Int}(undef, nb + 1)
    @inbounds for b in 1:nb
        bounds[b] = counts[b, 1] - n_old + 1
    end
    bounds[nb+1] = n_new - n_old + 1

    # NO early-out on n_new == n_old. PP's fused rotations take one here, sound for them
    # because a branching Pauli rotation always yields exactly one product, so no products
    # means nothing branched. Our columns can be diagonal-only -- every `:density` column
    # is -- and such a term is supported, produces no tail entry, and still needs its
    # coefficient scaled by the write pass.

    # the tail merge wants room for the sorted tail in aux beyond n_new (PP `_tailscratch`,
    # else it allocates): grow once capacity < n_new + n_tail, on the usual 1.5x schedule
    need = 2n_new - n_old
    capacity(c) < need && resize!(c, max(round(Int, 1.5 * n_new), need))

    # arrays fetched AFTER the resize
    let terms = storage(mainsum(c))[1], coeffs = storage(mainsum(c))[2]
        PropagationBase._eachtask(ntasks) do t
            r = partitioner[t]
            _branchwalk!(terms, coeffs, terms, coeffs, g.tmap, g.sites, walk,
                counts[:, t], first(r), last(r), Val(true), bmval)
        end
    end

    setactivesize!(c, n_new)
    # sorted prefix deliberately NOT reset: head terms are unchanged
    return bounds
end

"""
The fused branch test, shared by both passes so they cannot disagree: pass 1
undercounting by one silently corrupts the neighbouring tail block. Reads only
the two `Int8` side arrays, never `tmap.entries`.
"""
@inline _keeps(wloc, uloc, e::Int, wbudget::Int, ubudget::Int) =
    wloc[e] <= wbudget && uloc[e] <= ubudget

"""
Whole-column shortcut: this parent's budgets already clear every branch in the
column, so nothing prunes and both passes take their unfused form. Without it
the fused path is a net LOSS whenever the cutoff is loose -- measured 0.94x on
a 4x4 Hubbard at `max_weight=6`, where branch-time pruning removes under 5% of
the tail but pass 1 pays O(column length) on every term to find that out.
"""
@inline _colclears(wcolmax, ucolmax, col::Int, wbudget::Int, ubudget::Int) =
    wcolmax[col+1] <= wbudget && ucolmax[col+1] <= ubudget

"""
Per-parent cutoff budgets: what a branch's LOCAL counts may be, given what the
untouched remainder already spends. `wfull` and `xrest` are disjoint whole-mode
bit sets, so both counts are additive across them (`sitemask` sets both bits of
every touched mode) -- which is what lets a branch be rejected without ever
building its output term.
"""
@inline function _budgets(xrest::TTx, p_rest::TTx, bmask::TTx, wmax::Int, umax::Int) where {TTx}
    # p_rest == xor(xrest, xrest >> 1) & AM is compute_unpaired's masked word
    return wmax - count_ones(xrest & bmask), umax - count_ones(p_rest)
end

"""
Gatekeeper for the fused species cutoffs. Returns `nothing` when neither
`max_weight_up` nor `max_weight_dn` is finite, which erases every species test
from `_branchwalk!` (the `_spec*` helpers dispatch on it). Otherwise the four
scalars the walk needs: the full-width b-bit-premasked sector masks `upbm`/`dnbm`
(for the parent's `xrest` budget; widening a narrow `spin_mask` is correct for
the same reason as in `truncate!` -- the extra high modes are not in the
species) and the integer cutoffs `wupmax`/`wdnmax`. The per-entry local counts
live in the tmap, baked in at construction (`spin_weight=true`); a table built
without them cannot settle these cutoffs anywhere -- the merge no longer retests
them -- so it is refused, as is a runtime mask that disagrees on the gate's own
modes with the one the counts were built from.
"""
function _specsetup(tmap::DiracTransferMap{TT}, ::Type{TTx}, bmask::TTx,
    max_weight_up::Real, max_weight_dn::Real, up_mask, dn_mask) where {TT<:Integer,TTx<:Integer}
    (max_weight_up < Inf || max_weight_dn < Inf) || return nothing
    tmap.spin_weight || throw(ArgumentError(
        "max_weight_up/max_weight_dn on the vector backend need gate tables built with " *
        "spin_weight=true (and the same up_mask/dn_mask)"))
    upbm = max_weight_up < Inf ? convert(TTx, up_mask) & bmask : zero(TTx)
    dnbm = max_weight_dn < Inf ? convert(TTx, dn_mask) & bmask : zero(TTx)
    if (max_weight_up < Inf && upbm % TT != tmap.upmask) ||
       (max_weight_dn < Inf && dnbm % TT != tmap.dnmask)
        throw(ArgumentError("up_mask/dn_mask differ from the masks this gate's table was built with"))
    end
    wupmax = max_weight_up < Inf ? floor(Int, max_weight_up) : typemax(Int)
    wdnmax = max_weight_dn < Inf ? floor(Int, max_weight_dn) : typemax(Int)
    return (; upbm, dnbm, wupmax, wdnmax)
end

# the species halves of `_budgets`/`_colclears`/`_keeps`, erased by dispatch when
# no species cutoff is active (spec === nothing)
@inline _specbudgets(::Nothing, xrest) = (0, 0)
@inline _specbudgets(spec::NamedTuple, xrest) =
    (spec.wupmax - count_ones(xrest & spec.upbm), spec.wdnmax - count_ones(xrest & spec.dnbm))
@inline _speccolclears(::Nothing, wucolmax, wdcolmax, col::Int, wub::Int, wdb::Int) = true
@inline _speccolclears(::NamedTuple, wucolmax, wdcolmax, col::Int, wub::Int, wdb::Int) =
    wucolmax[col+1] <= wub && wdcolmax[col+1] <= wdb
@inline _speckeeps(::Nothing, wuloc, wdloc, e::Int, wub::Int, wdb::Int) = true
@inline _speckeeps(::NamedTuple, wuloc, wdloc, e::Int, wub::Int, wdb::Int) =
    wuloc[e] <= wub && wdloc[e] <= wdb

"""
The branch walk, run twice over the same task range: `Val(false)` counts the
branches it would append, `Val(true)` appends them. One function rather than a
separate count kernel and write kernel, so the two cannot drift -- which matters
more with per-task blocks than it did with per-term ones: a miscount no longer
corrupts just a neighbouring term, it shifts every later term in the task and
overruns into the next task's region.

`Val(DoWrite)` erases the entry read and the complex multiply from the count
pass, so counting stays table-only. This is where we part from PP's
`_fusedbranchwrite!`, whose count pass must build every product because its
weight test needs one; ours reads the precomputed `wloc`/`uloc`, so it never
touches `tmap.entries` at all.

`Val(FusedWeight)` likewise erases the cutoff machinery when neither cutoff is
finite, leaving the plain every-branch-is-appended walk.

`cursors` is the one place the two passes differ in meaning and not in code: a
branch lands at `pos = (cursors[b] += 1)`, so starting the vector at zero counts
and starting it at "one less than the block start" writes. `Val(BranchMajor)`
picks `b`: the entry's own branch index, giving one block per `d ∈ D \\ {0}`, or
a single shared cursor, giving the parent-major tail. Nothing is returned; the
caller reads `cursors` back.

Branches go to `out_terms`/`out_coeffs`: the walked arrays themselves for the
vector cache (the tail past the active terms), a zone's outbox for a multi sum.
The diagonal always rewrites the walked slot.
"""
@inline _branchwalk!(terms, coeffs, out_terms, out_coeffs, tmap::DiracTransferMap, sites, walk::NamedTuple,
    cursors::Vector{Int}, lo::Int, hi::Int, dowrite::Val, branchmajor::Val) =
    _branchwalk!(terms, coeffs, out_terms, out_coeffs, tmap, walk.entries, sites, walk.mask, walk.AM, walk.bmask,
        walk.wmax, walk.umax, walk.spec, cursors, lo, hi, walk.fwval, dowrite, branchmajor)

@inline function _branchwalk!(terms, coeffs, out_terms, out_coeffs, tmap::DiracTransferMap,
    entries::Vector{Tuple{TTx,TTx,ComplexF64}}, sites,
    mask::TTx, AM::TTx, bmask::TTx, wmax::Int, umax::Int, spec::Union{Nothing,NamedTuple},
    cursors::Vector{Int}, lo::Int, hi::Int,
    ::Val{FusedWeight}, ::Val{DoWrite}, ::Val{BranchMajor}
) where {TTx,FusedWeight,DoWrite,BranchMajor}

    offsets = tmap.offsets
    wloc, uloc = tmap.wloc, tmap.uloc
    wcolmax, ucolmax = tmap.wcolmax, tmap.ucolmax
    wuloc, wdloc = tmap.wuloc, tmap.wdloc
    wucolmax, wdcolmax = tmap.wucolmax, tmap.wdcolmax
    branchof = tmap.branchof

    @inbounds for ii in lo:hi
        x = terms[ii]
        iszero(x & mask) && continue

        xrest = x & ~mask
        p_rest = _parityvec(xrest, AM)
        col = _column(x, sites)
        elo, ehi = offsets[col+1], offsets[col+2] - 1

        # read before the diagonal overwrites the slot: every branch scales the ORIGINAL
        coeff = DoWrite ? coeffs[ii] : zero(eltype(coeffs))

        # entry elo is the diagonal (`_diagfirst!` build invariant): its output IS x, so the
        # slot keeps its term, only the coefficient is rewritten, and no cutoff can reject it
        if DoWrite
            _, s1, c1 = entries[elo]
            coeffs[ii] = coeff * (isodd(count_ones(p_rest & s1)) ? -c1 : c1)
        end

        # decided ONCE per parent, not per entry: on a loose cutoff a per-entry test costs
        # more than the pruning saves (measured 0.94x before this shortcut existed)
        wbudget, ubudget = 0, 0
        wub, wdb = 0, 0
        prune = false
        if FusedWeight
            wbudget, ubudget = _budgets(xrest, p_rest, bmask, wmax, umax)
            wub, wdb = _specbudgets(spec, xrest)
            prune = !(_colclears(wcolmax, ucolmax, col, wbudget, ubudget) &&
                      _speccolclears(spec, wucolmax, wdcolmax, col, wub, wdb))
        end

        for e in (elo+1):ehi
            if FusedWeight && prune
                (_keeps(wloc, uloc, e, wbudget, ubudget) &&
                 _speckeeps(spec, wuloc, wdloc, e, wub, wdb)) || continue
            end
            b = BranchMajor ? Int(branchof[e]) : 1
            pos = (cursors[b] += 1)
            if DoWrite
                wfull, sigmask, ce = entries[e]
                _putbranch!(out_terms, out_coeffs, b, pos, wfull | xrest,
                    coeff * (isodd(count_ones(p_rest & sigmask)) ? -ce : ce))
            end
        end
    end

    return
end

"""
Where a branch lands: slot `pos` of flat output arrays (the vector cache's tail), or slot `pos`
of block `b` of a zone's `_Blocks` (`MultiDiracPropagationCache.boxes`), which grows on demand --
the zone is single-threaded, so no count pass has to size it first. Growth doubles, and a block
keeps its capacity from gate to gate, so after the first few gates it never reallocates.
"""
@inline function _putbranch!(out_terms, out_coeffs, b::Int, pos::Int, x, c)
    @inbounds out_terms[pos] = x
    @inbounds out_coeffs[pos] = c
    return
end

struct _Blocks{V<:VectorDiracSum}
    blocks::Vector{V}
end

@inline function _putbranch!(out::_Blocks, _, b::Int, pos::Int, x, c)
    @inbounds blk = out.blocks[b]
    pos > length(blk.terms) && resize!(blk, max(2pos, 1024))
    @inbounds blk.terms[pos] = x
    @inbounds blk.coeffs[pos] = c
    return
end

# ------------------------------------------------------------------ #
#                             propagate!                               #
# ------------------------------------------------------------------ #

"""
    propagate!(circuit::AbstractVector{<:FGateLookup}, cache_or_state;
               min_abs_coeff=1e-10, max_weight=Inf, max_unpaired=Inf,
               max_weight_up=Inf, max_weight_dn=Inf, up_mask=nothing, dn_mask=nothing,
               thread=true)

Heisenberg-picture propagation through `circuit`. A method extension of
`PropagationBase.propagate!`: called with a bare `VectorDiracSum` or
`MultiDiracSum`, the generic wrapper puts it in a fresh cache (via the
`PropagationCache` hook), calls this cache-level method, and hands the very
same object back carrying the result.

`min_abs_coeff`, `max_weight` and `max_unpaired` mean what they do in `truncate!`.
The term-only cutoffs (`max_weight`, `max_unpaired`, `max_weight_up`/`max_weight_dn`)
are settled inside the apply, `min_abs_coeff` on the merged coefficient (see
`applymergetruncate!`). `thread` reaches every per-gate apply, merge and
truncation, so `thread=false` really is serial throughout.

`circuit` is given in CHRONOLOGICAL (Schrödinger-picture) order, e.g.
`circuit[1]` is the gate applied first. Since `|ψ(τ)⟩ = G_m ⋯ G_1 |ψ(0)⟩`,
the Heisenberg observable `O(τ) = U†OU = G_1†(⋯(G_m† O G_m)⋯)G_1` is built
by conjugating with the CHRONOLOGICALLY LAST gate first and working
backwards -- so `propagate!` walks the circuit in reverse. This matches the
convention used by `MajoranaPropagation.propagate!` ("the circuit is
applied ... in reverse order"), which matters when comparing the two
packages on the identical gate sequence.

The `::Nothing` third argument mirrors PP's `params=nothing` slot for
`StaticGate` circuits: PP's sum-level `propagate!(circuit, sum)` forwards
an explicit `nothing` to the cache-level call, and this method must win
that dispatch (PP's generic loop would apply the circuit in the order
given, without the Heisenberg reversal).
"""
function PropagationBase.propagate!(
    circuit::AbstractVector{<:FGateLookup}, c::AbstractDiracPropagationCache, ::Nothing=nothing;
    min_abs_coeff::Real=1e-10, max_weight::Real=Inf, max_unpaired::Real=Inf,
    max_weight_up::Real=Inf, max_weight_dn::Real=Inf, up_mask=nothing, dn_mask=nothing,
    thread::Bool=true, kwargs...
)
    # the fused apply tests the branches it produces, never the terms already there, and every
    # later gate inherits an in-bounds head from the previous merge -- so the input needs the one
    # sweep the loop cannot give it. Cheap: it runs on the smallest the sum will ever be.
    # It only ever bites on an input that already violates the cutoffs, and only visibly for
    # `max_unpaired`, which is not monotone -- a too-unpaired input term can branch back under
    # the cutoff, so leaving it in would let it contribute.
    (max_weight < Inf || max_unpaired < Inf || max_weight_up < Inf || max_weight_dn < Inf) &&
        truncate!(c; max_weight=max_weight, max_unpaired=max_unpaired,
            max_weight_up=max_weight_up, max_weight_dn=max_weight_dn,
            up_mask=up_mask, dn_mask=dn_mask, thread=thread)

    # `kwargs...` rides along so anything `truncate!` grows later (and `customtruncfunc`
    # today) reaches the per-gate truncation instead of being silently swallowed here
    _gateloop(c, thread) do
        _sweep!(collect(Iterators.reverse(circuit)), c; thread=thread,
            min_abs_coeff=min_abs_coeff, max_weight=max_weight, max_unpaired=max_unpaired,
            max_weight_up=max_weight_up, max_weight_dn=max_weight_dn,
            up_mask=up_mask, dn_mask=dn_mask, kwargs...)
    end
    return c
end

"""
    _sweep!(gates, c; kwargs...)

The circuit (already in application order) through the cache: gate by gate for every cache
but the multi sum of array zones, which fuses the merge of one gate with the branch of the
next (`_multisweep!`).
"""
function _sweep!(gates::AbstractVector{<:FGateLookup}, c::AbstractDiracPropagationCache; kwargs...)
    for g in gates
        applymergetruncate!(g, c; kwargs...)
    end
    return
end
