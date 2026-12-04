# ------------------------------------------------------------------ #
#          structure-aware tail merge for the vector cache             #
# ------------------------------------------------------------------ #
#
# Every entry the apply appends is (parent & ~mask) | w: the changed bits are
# confined to the gate's site mask, and the inserted patterns w come from the
# gate's table. There are two ways to sort that, and which one runs is decided
# by `DiracTransferMap.xorsortable`, which also decided the tail's layout.
# This file decides and drives; the sorts and merges themselves live in
# `src/sorting.jl`.
#
#
# 1. THE XOR-BRANCH PATH (`_xorbranchmerge!`)
#
# Every output of a column is `input ≻ d` for one `d` in the gate's fixed set
# `D` -- the XOR orbit the splitting rule of PRA 111.042825 / arXiv 2510.23923
# moves a string around (see `DiracTransferMap` for how `D` is read off the
# table, and how big it is per kind). Laying the tail out BRANCH-major then
# makes block b exactly `{parent ≻ branchmasks[b]}` in ascending parent order,
# which is PP's `xorsortedtailmerge!` precondition verbatim: `_xorsorttail!`
# sorts each block in one pure block-copy pass per contiguous bit-group of the
# mask, with no comparisons at all. For instance:
#
#   :densitydensity(i,j)  2 blocks, mask 0b11 at one site -- 1 group, 1 pass
#   :hopping(i,j)         3 blocks: swap the creation bits (2 groups), swap the
#                         annihilation bits (2), swap both (1 if adjacent, else 2)
#   :givens(i,j)          the same 3 blocks (same support, real coefficients)
#
# The sorted blocks are then folded pairwise (`_foldblocks!`, `_parmergepairs!`)
# and handed to PP's own `_mergesortedhead!`. That fold is the whole cost of the
# path -- ceil(log2 nblocks) passes over the tail -- and `_usexorbranch` is
# where it is weighed against path 2.
#
#
# 2. THE A-RUN PATH (`_lookupsorttail!`)
#
# Here the tail stays parent-major and is sorted structurally:
#
# - the tail is already (non-strictly) sorted on every bit ABOVE the top
#   site, inherited from the sorted parents; disorder lives only inside
#   "A-runs", maximal stretches of tail terms equal on those bits;
# - within an A-run, a stable counting bucket by the new field groups the
#   entries by output pattern; inside a bucket the untouched bits come from
#   the parents, ordered by (parent's old field, untouched bits), so for
#   adjacent sites each bucket is a concatenation of at most 4^k ascending
#   runs -- INDEPENDENT of the run length -- and a bottom-up natural merge
#   sort finishes it in at most 2k passes;
# - for a NON-adjacent pair of sites, middle bits M sit between the two new
#   fields, so the bucket is by the top field only; parents sorted by
#   (old top, M, old low, below) make the bucket ≤ 4 M-sorted runs (one per
#   old top pattern: a column's tail entries carry distinct top fields, so
#   each parent lands in a bucket at most once), a stable merge on M orders
#   them, and every block of equal M is then ≤ 16 ascending runs.
#
# Total O(n_tail) up to small constants, operating on (term, coeff) pairs
# directly, so the generic path's sortperm! + permute gather disappears too.
# A-runs are independent, so the tail is sorted in chunks cut at A-run
# boundaries, one task each; an A-run too long for one task (gates on the top
# sites: few or no A bits) is bucketed by a parallel counting sort -- per-chunk
# histograms, prefix, per-chunk stable scatter -- with the bucket key extended
# by the sites just below the field (middle sites for a non-adjacent pair) so
# that the per-bucket merges, one task each, outnumber the threads. Unsorted
# heads, small tails, and sites too scattered for the argument above (see
# `_arunable`) fall back to the generic merge! -- which is why a gate failing
# `_arunable` takes path 1 at ANY block count.

# below this many appended terms the generic merge! is not worth beating
const _MIN_LOOKUP_TAIL = 64

"""
    lookupsortedtailmerge!(c::VectorDiracPropagationCache, g::FGateLookup, bounds, sorted_before; thread=true, truncfunc=nothing, kwargs...)

`sortedtailmerge!` for a tail appended by `applytoall!(g, c)`, which also
returned `bounds`, its block boundaries. Takes the xor-branch path or the A-run
path per the file header, and the generic `merge!` when neither applies -- an
unsorted head, a tail too short to be worth beating, a non-CPU array, or (for
the A-run path) sites too scattered.

`xorpath` says the tail IS laid out branch-major, which is `applytoall!`'s own
choice (`_usexorbranch`) on the vector cache; a multi sum always lays it out so
and says so here.

`truncfunc(term, merged_coeff)` drops a term when it returns `true`, seeing the
coefficient AFTER merging (PP's `sortedtailmerge!` convention). Passing the
truncation here instead of running a separate `truncate!` saves a whole pass
over every term; see `applymergetruncate!` for which predicates may go here.
"""
function lookupsortedtailmerge!(c::VectorDiracPropagationCache, g::FGateLookup, bounds,
    sorted_before::Bool; thread::Bool=true, truncfunc=nothing, xorpath::Bool=_usexorbranch(g),
    blocksources=nothing, kwargs...)
    n_old = sortedprefix(mainsum(c))
    n_new = activesize(c)
    n_tail = n_new - n_old

    sites = g.sites
    s_lo, s_hi = extrema(sites)
    k = length(sites)
    contiguous = s_hi - s_lo == k - 1
    xorpath = xorpath && bounds !== nothing
    main_terms, main_coeffs, aux_terms, aux_coeffs = PropagationBase._mainauxarrays(c)

    if !(sorted_before && n_tail >= _MIN_LOOKUP_TAIL && (xorpath || _arunable(g)) &&
         PropagationBase._iscpuarray(terms(mainsum(c))))
        blocksources === nothing || _pullcopy!(main_terms, main_coeffs, n_old, bounds, blocksources)
        return PropagationBase.mergeandtruncate!(truncfunc, c; thread=thread)
    end

    xorpath && return _xorbranchmerge!(c, g.tmap, bounds, n_old, n_new, n_tail, truncfunc, thread, blocksources)
    blocksources === nothing || _pullcopy!(main_terms, main_coeffs, n_old, bounds, blocksources)

    # bucket key (field shift, bucket count) and middle-bits shift; mshift == 0: no bits between the sites
    ashift = 2s_hi
    fshift, nbuckets, mshift = contiguous ? (2s_lo - 2, 1 << 2k, 0) : (2s_hi - 2, 4, 2s_lo)

    src_t = view(main_terms, n_old+1:n_new)
    src_c = view(main_coeffs, n_old+1:n_new)

    # cut the tail at the A-run boundaries nearest to n_tail*j/ntasks: chunks never split an
    # A-run and the A bits are non-decreasing along the tail, so chunk-local sorts compose
    ntasks = maxtasks(thread)
    bounds = [1]
    for j in 1:ntasks-1
        p = (n_tail * j) ÷ ntasks
        p < bounds[end] && continue
        @inbounds while p < n_tail && (src_t[p+1] >> ashift) == (src_t[p] >> ashift)
            p += 1
        end
        p >= n_tail && break
        push!(bounds, p + 1)
    end
    push!(bounds, n_tail + 1)
    nchunks = length(bounds) - 1

    scratch_t, scratch_c = PropagationBase._tailscratch(aux_terms, aux_coeffs, n_new, n_tail, main_terms, main_coeffs)
    dst_t = view(scratch_t, 1:n_tail)
    dst_c = view(scratch_c, 1:n_tail)

    PropagationBase._eachtask(nchunks) do j
        r = bounds[j]:bounds[j+1]-1
        _lookupsorttail!(view(dst_t, r), view(dst_c, r), view(src_t, r), view(src_c, r),
            ashift, fshift, nbuckets, mshift, ntasks)
    end

    # upstream (PauliPropagation._mergesortedhead!): two full passes (count, then write) buy
    # the exact per-task write offsets; the dry run is ~40% of its samples in the t0.jl profiles
    return PropagationBase._mergesortedhead!(c, aux_terms, aux_coeffs, main_terms, main_coeffs,
        n_old, dst_t, dst_c, n_tail, truncfunc, thread)
end

# ------------------------------------------------------------------ #
#                        1. the xor-branch path                        #
# ------------------------------------------------------------------ #

# every block xor-sorted in place in the tail `main[n_old+1:...]` (the blocks laid out per `bounds`),
# ping-ponging with `scratch`; with `blocksources` the first pass of each block reads it from its
# source arrays instead, which is the copy into the tail the multi step would otherwise need
function _xorsortblocks!(main_t, main_c, scratch_t, scratch_c, tmap::DiracTransferMap, bounds, n_old::Int,
    blocksources, thread::Bool)
    TTx = eltype(main_t)
    nb = length(tmap.branchmasks)
    for b in 1:nb
        lo, hi = bounds[b], bounds[b+1] - 1
        if hi <= lo                             # a block of 0 or 1 term is sorted already
            blocksources === nothing || hi < lo ||
                PropagationBase._copyblock!(main_t, main_c, blocksources[b][1], blocksources[b][2], n_old + lo, blocksources[b][3], 1)
            continue
        end
        # the groups are recomputed in the OBSERVABLE's type: their `above` masks are
        # width-dependent, and the table's own TT is only as wide as the gate's top site
        groups = PropagationBase._maskgroups(TTx(tmap.branchmasks[b]))
        a_t = view(main_t, n_old+lo:n_old+hi)
        a_c = view(main_c, n_old+lo:n_old+hi)
        b_t = view(scratch_t, lo:hi)
        b_c = view(scratch_c, lo:hi)
        if blocksources === nothing
            res_t, _ = PropagationBase._xorsorttail!(groups, a_t, a_c, b_t, b_c; thread=thread)
        else
            src_t, src_c, slo = blocksources[b]
            s_t = view(src_t, slo:slo+hi-lo)
            s_c = view(src_c, slo:slo+hi-lo)
            k = length(groups)
            first_t, first_c, other_t, other_c = isodd(k) ? (a_t, a_c, b_t, b_c) : (b_t, b_c, a_t, a_c)
            group, above = groups[k]            # highest group first, as `_xorsorttail!`
            PropagationBase._xorpass!(first_t, first_c, s_t, s_c, group, above; thread=thread)
            res_t, _ = PropagationBase._xorsorttail!(view(groups, 1:k-1), first_t, first_c, other_t, other_c; thread=thread)
        end
        res_t === a_t ||
            PropagationBase._copyblock!(main_t, main_c, scratch_t, scratch_c, n_old + lo, lo, hi - lo + 1)
    end
    return
end

"""
    _xorbranchmerge!(c, tmap, bounds, n_old, n_new, n_tail, truncfunc, thread, blocksources=nothing)

The tail is one contiguous block per branch, block `b` holding
`parent ⊻ branchmasks[b]` in ascending parent order. Each is sorted IN PLACE by
`PauliPropagation`'s `_xorsorttail!` -- one block-copy pass per contiguous
bit-group of the mask, no comparisons -- leaving head and blocks as `nb+1`
sorted runs of `main[1:n_new]` for a single multiway merge.

`_xorsorttail!` ping-pongs between the two pairs it is given and hands back
whichever holds the result, so a block that took an odd number of passes is
copied back out of the scratch half.

With `blocksources` (the multi step: block `b` still sits in another zone's box,
`blocksources[b] = (terms, coeffs, lo)`), the first pass reads it there -- the
copy into the tail that the box would otherwise need -- and the pass count's
parity picks which half it writes, so the last pass always lands in the tail.
Every branch mask is nonzero (`D \\ {0}`), hence has a group, hence a pass.
"""
function _xorbranchmerge!(c::VectorDiracPropagationCache, tmap::DiracTransferMap, bounds,
    n_old::Int, n_new::Int, n_tail::Int, truncfunc, thread::Bool, blocksources=nothing)

    main_t, main_c, aux_t, aux_c = PropagationBase._mainauxarrays(c)
    scratch_t, scratch_c = PropagationBase._tailscratch(aux_t, aux_c, n_new, n_tail, main_t, main_c)

    _xorsortblocks!(main_t, main_c, scratch_t, scratch_c, tmap, bounds, n_old, blocksources, thread)

    tail_t = view(main_t, n_old+1:n_new)
    tail_c = view(main_c, n_old+1:n_new)
    buf_t = view(scratch_t, 1:n_tail)
    buf_c = view(scratch_c, 1:n_tail)
    in_tail = _foldblocks!(tail_t, tail_c, buf_t, buf_c, copy(bounds), thread)
    sorted_t, sorted_c = in_tail ? (tail_t, tail_c) : (buf_t, buf_c)

    return PropagationBase._mergesortedhead!(c, aux_t, aux_c, main_t, main_c,
        n_old, sorted_t, sorted_c, n_tail, truncfunc, thread)
end

"""
Per-gate override of the apply -> merge -> truncate step (the hook
`PropagationBase.applymergetruncate!` documents for exactly this): the merge is
routed through `lookupsortedtailmerge!`, which knows the gate's sites.

This is TWO passes, not three. `applytoall!`
settles `max_weight`/`max_unpaired` and the species cutoffs
`max_weight_up`/`max_weight_dn` as it produces branches, so the merge only
has to carry what the coefficient decides -- retesting the term-only cutoffs on
every merged term would be paying for them twice. What may and may not move
into the apply, following `PauliPropagation.Performance`'s `_coefftruncfunc`:

- term-only predicates (weight, per-species weight, unpaired count) CAN:
  merging never changes the term, so the answer is the same wherever it is
  asked;
- `min_abs_coeff` and `customtruncfunc` CANNOT: a small product still shifts a
  term it collides with, so dropping it before the merge leaves that term
  wrong. They run here, on the merged coefficient.
"""
function PropagationBase.applymergetruncate!(g::FGateLookup, c::VectorDiracPropagationCache;
    thread::Bool=true, min_abs_coeff::Real=0.0, customtruncfunc=nothing, kwargs...)
    sorted_before = sortedprefix(mainsum(c)) == activesize(c)
    bounds = applytoall!(g, c; thread=thread, kwargs...)
    lookupsortedtailmerge!(c, g, bounds, sorted_before; thread=thread,
        truncfunc=_coefftruncfunc(min_abs_coeff, customtruncfunc))
    return
end

# what the merge still has to decide once the apply has settled the term-only cutoffs
_coefftruncfunc(min_abs_coeff, customtruncfunc) = (x, coeff) ->
    _truncatemincoeff(coeff, min_abs_coeff) ||
    (!isnothing(customtruncfunc) && customtruncfunc(x, coeff))

# ------------------------------------------------------------------ #
#                 the same step on a MultiDiracSum                     #
# ------------------------------------------------------------------ #
#
# The zone assignment is linear, zone(x ⊻ d) = zone(x) ⊻ zonebits(d), and branch b of
# every term is `x ⊻ branchmasks[b]`. So the branch-major tail of a zone is one block
# per TARGET zone already: block b of zone z belongs, whole, to zone z ⊻ zonebits(d_b).
# Seen from the owner, it receives exactly one block per branch, block b from the zone
# `owner ⊻ zonebits(d_b)`, holding `parent ⊻ d_b` in that zone's ascending parent
# order -- the vector cache's tail layout, block for block. Hence two rounds over the
# zones, each zone on its own thread:
#
#   1. branch: a zone rescales its terms in place (the diagonal keeps the term, so it
#      keeps the zone and the sorted prefix) and appends its branches to its own blocks
#      (`MultiDiracPropagationCache.boxes`, one growable array per branch), whatever zones
#      own them -- no count pass: the zone is single-threaded, the blocks grow as written;
#   2. merge: an owner runs `lookupsortedtailmerge!` on its zone cache, single-threaded,
#      reading its blocks out of the other zones' boxes where they are (the xor sort's
#      first pass is the copy; the other merge paths copy them into the tail first).
#
# No task writes anything another task reads in the same round.

"""
Round 1 for one zone: `applytoall!`'s write pass as a single task, with the branches
appended branch-major to `blocks` (block `b` for `branchmasks[b]`) instead of past the
active terms. Returns the number of terms written to each block; the blocks keep whatever
capacity they had beyond that.

`walk` is `_walkargs`' bundle, built once per gate by the caller and passed
POSITIONALLY: its type carries the `Val`s that erase the unused cutoff tests from
`_branchwalk!`, and this function has to be compiled for it. Building it in here
from keywords left the walk 2-3x slower (measured, 4x4 tV at 3.6M terms).
"""
function _branchtobox!(g::FGateLookup, zc::VectorDiracPropagationCache, blocks::Vector{<:VectorDiracSum}, walk::NamedTuple)
    n_old = activesize(zc)
    counts = zeros(Int, nbranches(g.tmap))
    n_old == 0 && return counts
    terms, coeffs = storage(mainsum(zc))
    _branchwalk!(terms, coeffs, _Blocks(blocks), nothing, g.tmap, g.sites, walk, counts, 1, n_old, Val(true), Val(true))
    return counts
end

"""
Round 2's layout for one owner: block `b` comes out of the blocks (parity `p`) of zone
`(owner-1) ⊻ zbits[b]` and will occupy the tail past the owner's active terms in
branch order. Makes room for it and returns `(obounds, srcs)`: the owner's block
boundaries relative to its tail start, and per block the source block's arrays and the
block's first index in them (1). Nothing is copied: the merge reads the blocks there.
"""
function _pullblocks!(c::MultiDiracPropagationCache, owner::Int, zbits::Vector{Int}, counts::Vector{Vector{Int}}, p::Int)
    zc = zonecaches(c)[owner]
    n_old = activesize(zc)
    nb = length(zbits)

    obounds = Vector{Int}(undef, nb + 1)
    acc = 0
    @inbounds for b in 1:nb
        obounds[b] = acc + 1
        acc += counts[((owner-1)⊻zbits[b])+1][b]
    end
    obounds[nb+1] = acc + 1

    # room for the tail, and for the tail merge's sorted copy of it beyond that (as `applytoall!`)
    n_new = n_old + acc
    need = n_new + acc
    capacity(zc) < need && resize!(zc, max(round(Int, 1.5 * n_new), need))
    setactivesize!(zc, n_new)

    srcs = [(blk = c.boxes[source, p][b]; (blk.terms, blk.coeffs, 1))
            for (b, source) in enumerate(((owner - 1) ⊻ zb) + 1 for zb in zbits)]
    return obounds, srcs
end

# the tail as the merge paths other than the xor sort expect it: every block copied into place
function _pullcopy!(main_t, main_c, n_old::Int, bounds, srcs)
    @inbounds for b in eachindex(srcs)
        src_t, src_c, lo = srcs[b]
        PropagationBase._copyblock!(main_t, main_c, src_t, src_c, n_old + bounds[b], lo, bounds[b+1] - bounds[b])
    end
    return
end

# the two-round step as it stands on its own: branch round into the blocks of parity 1, merge
# round; the sweep falls back to it gate by gate when it cannot fuse
function _multistep!(g::FGateLookup, c::MultiDiracPropagationCache;
    thread::Bool=true, min_abs_coeff::Real=0.0, customtruncfunc=nothing, kwargs...)
    PropagationBase._checkauxempty(c)
    zcs = zonecaches(c)
    nz = length(zcs)

    # a block is `parent ⊻ d` in its SOURCE's order, so every zone has to be sorted for any
    # owner to xor-sort; they all are after any merge, so one flag for all of them is enough
    sorted_before = all(zc -> sortedprefix(mainsum(zc)) == activesize(zc), zcs)
    TTx = termtype(c)
    zonemasks = zonemap(c).masks
    zbits = [PropagationBase._zonebits(TTx(d), zonemasks) for d in g.tmap.branchmasks]

    walk = _walkargs(g, TTx; kwargs...)
    nb = nbranches(g.tmap)
    counts = Vector{Vector{Int}}(undef, nz)
    PropagationBase._eachzone(c, thread) do z
        counts[z] = _branchtobox!(g, zcs[z], _blocks!(c, z, 1, nb), walk)
    end

    truncfunc = _coefftruncfunc(min_abs_coeff, customtruncfunc)
    PropagationBase._eachzone(c, thread) do owner
        obounds, srcs = _pullblocks!(c, owner, zbits, counts, 1)
        lookupsortedtailmerge!(zcs[owner], g, obounds, sorted_before;
            thread=false, truncfunc=truncfunc, xorpath=g.tmap.xorsortable, blocksources=srcs)
    end
    PropagationBase._syncsums!(c)
    return
end

# ------------------------------------------------------------------ #
#              the fused sweep: merge of gate k, branch of k+1         #
# ------------------------------------------------------------------ #
#
# Gate k's merge round visits every kept term of a zone once. Gate k+1's branch round would
# visit them all again, so the sweep does gate k+1's walk on each term AS the merge emits it:
# the merged coefficient passes `truncfunc` first (what the merge decides), then the diagonal
# of gate k+1 rescales it in the slot it was just written to and its branches for gate k+1 go
# to the zone's blocks -- the same operations, in the same order, as the two rounds, so the
# result is bit-identical. Per gate that leaves ONE round (and one barrier), and the branch
# read of the whole state is gone.
#
# Zone z's blocks for gate k+1 are written in the same round in which other zones still read
# z's blocks for gate k (the xor sort's first pass), hence two parities of blocks: round k
# reads parity p_k and writes parity p_{k+1}, and no zone touches the latter until round k+1.
#
# The first gate has no merge to ride on, so it gets a standalone branch round; so does any
# gate after a merge that could not xor-sort (an unsorted input), which takes the generic
# merge and emits nothing. The sweep fuses only when every gate's tail can be laid out
# branch-major (`xorsortable`, or no branches at all); otherwise it is `_multistep!` gate by gate.

# emit for the last gate: PP's write-if-kept
struct _NoEmit{F}
    truncfunc::F
end
@inline (e::_NoEmit)(out_t, out_c, w::Int, x, c) =
    PropagationBase._writekept!(out_t, out_c, w, x, c, e.truncfunc, Val(true))

# emit for a gate followed by another: write if kept, then that gate's walk on the one slot
struct _Emit{F,W<:NamedTuple,B<:_Blocks,TM<:DiracTransferMap}
    truncfunc::F
    walk::W
    blocks::B
    tmap::TM
    sites::Vector{Int}
    cursors::Vector{Int}
end
@inline function (e::_Emit)(out_t, out_c, w::Int, x, c)
    w2 = PropagationBase._writekept!(out_t, out_c, w, x, c, e.truncfunc, Val(true))
    w2 == w && return w
    _branchwalk!(out_t, out_c, e.blocks, nothing, e.tmap, e.sites, e.walk, e.cursors, w, w, Val(true), Val(true))
    return w2
end

# the merge round of one owner: its blocks xor-sorted out of their sources, folded, and merged
# into the head through `emit`
function _xormergeemit!(c::VectorDiracPropagationCache, tmap::DiracTransferMap, bounds, srcs, emit)
    n_old = sortedprefix(mainsum(c))
    n_new = activesize(c)
    n_tail = n_new - n_old
    main_t, main_c, aux_t, aux_c = PropagationBase._mainauxarrays(c)
    scratch_t, scratch_c = PropagationBase._tailscratch(aux_t, aux_c, n_new, n_tail, main_t, main_c)

    _xorsortblocks!(main_t, main_c, scratch_t, scratch_c, tmap, bounds, n_old, srcs, false)

    tail_t = view(main_t, n_old+1:n_new)
    tail_c = view(main_c, n_old+1:n_new)
    buf_t = view(scratch_t, 1:n_tail)
    buf_c = view(scratch_c, 1:n_tail)
    in_tail = _foldblocks!(tail_t, tail_c, buf_t, buf_c, copy(bounds), false)
    sorted_t, sorted_c = in_tail ? (tail_t, tail_c) : (buf_t, buf_c)

    PropagationBase._checkfits(n_old, main_t, main_c)
    PropagationBase._checkfits(n_new, aux_t, aux_c)
    n = _mergeemit!(aux_t, aux_c, main_t, main_c, n_old, sorted_t, sorted_c, n_tail, emit)
    PropagationBase._commitwrite!(c, n, n)
    return
end

_sweep!(gates::AbstractVector{<:FGateLookup},
    c::MultiDiracPropagationCache{<:MultiDiracSum,<:VectorDiracPropagationCache}; kwargs...) =
    _multisweep!(gates, c; kwargs...)

function _multisweep!(gates::AbstractVector{<:FGateLookup}, c::MultiDiracPropagationCache;
    thread::Bool=true, min_abs_coeff::Real=0.0, customtruncfunc=nothing, kwargs...)
    isempty(gates) && return
    if !all(g -> g.tmap.xorsortable || nbranches(g.tmap) == 0, gates)
        for g in gates
            _multistep!(g, c; thread, min_abs_coeff, customtruncfunc, kwargs...)
        end
        return
    end

    PropagationBase._checkauxempty(c)
    zcs = zonecaches(c)
    nz = length(zcs)
    TTx = termtype(c)
    zonemasks = zonemap(c).masks
    truncfunc = _coefftruncfunc(min_abs_coeff, customtruncfunc)
    walks = [_walkargs(g, TTx; kwargs...) for g in gates]
    zbits = [[PropagationBase._zonebits(TTx(d), zonemasks) for d in g.tmap.branchmasks] for g in gates]
    counts = [Vector{Vector{Int}}(undef, nz) for _ in gates]   # counts[k][z][b]: block sizes of gate k

    pending = false                                 # gate k's blocks were filled by round k-1
    for k in eachindex(gates)
        g = gates[k]
        p = 1 + (k & 1)
        # a block is `parent ⊻ d` in its SOURCE's order, so every zone has to be sorted for any owner
        # to xor-sort; they all are after any merge, so one flag for all of them is enough
        sorted_before = all(zc -> sortedprefix(mainsum(zc)) == activesize(zc), zcs)

        if !pending
            nb = nbranches(g.tmap)
            PropagationBase._eachzone(c, thread) do z
                counts[k][z] = _branchtobox!(g, zcs[z], _blocks!(c, z, p, nb), walks[k])
            end
        end

        if !sorted_before
            # no xor sort on an unsorted head: the generic merge, and nothing to fuse into it
            PropagationBase._eachzone(c, thread) do owner
                obounds, srcs = _pullblocks!(c, owner, zbits[k], counts[k], p)
                lookupsortedtailmerge!(zcs[owner], g, obounds, false;
                    thread=false, truncfunc=truncfunc, xorpath=true, blocksources=srcs)
            end
            pending = false
        else
            next = k < length(gates) ? k + 1 : 0
            nbn = next == 0 ? 0 : nbranches(gates[next].tmap)
            PropagationBase._eachzone(c, thread) do owner
                obounds, srcs = _pullblocks!(c, owner, zbits[k], counts[k], p)
                if next == 0
                    _xormergeemit!(zcs[owner], g.tmap, obounds, srcs, _NoEmit(truncfunc))
                else
                    gn = gates[next]
                    emit = _Emit(truncfunc, walks[next], _Blocks(_blocks!(c, owner, 3 - p, nbn)), gn.tmap, gn.sites,
                        zeros(Int, nbn))
                    _xormergeemit!(zcs[owner], g.tmap, obounds, srcs, emit)
                    counts[next][owner] = emit.cursors
                end
            end
            pending = next != 0
        end
        PropagationBase._syncsums!(c)
    end
    return
end
