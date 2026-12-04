# ------------------------------------------------------------------ #
#        MultiDiracSum: a Dirac sum split over one zone per thread     #
# ------------------------------------------------------------------ #
#
# Mirrors `PauliPropagation`'s `MultiPauliSum`. Everything below the two types
# comes from the `MultiSumStorage` trait in `PropagationBase`, which the sum
# carries by returning its zones from `storage`.

"""
    MultiDiracSum(dsum::AbstractDiracSum, n_zones=defaultnzones())

A Dirac sum split over `n_zones` work zones (a power of two), each a sum of the
type it was built from and owned by one thread: `MultiDiracSum(VectorDiracSum(O))`
has `VectorDiracSum` zones. `zoneof` assigns every term to exactly one zone, so
all copies of a term meet in the same zone and a merge never looks beyond it.
Work inside a zone is single-threaded; all parallelism comes from the zones.

The assignment is linear over GF(2), `zone(x ⊻ d) = zone(x) ⊻ zonebits(d)`, and
every branch of an `FGateLookup` is `x ⊻ d` for one `d` of the gate's fixed set
`D` (see `DiracTransferMap`). A zone therefore sends each branch block to ONE
other zone, which is what the multi sweep (`_multisweep!`) is built on.

`is_spinful` is read off the zones rather than stored: `PropagationBase` builds
multi sums as `TS(nsites, zones, zonemap)`.
"""
struct MultiDiracSum{TS<:AbstractDiracSum,ZM<:ZoneMap} <: AbstractDiracSum
    nsites::Int
    zones::Vector{TS}
    zonemap::ZM

    # a zone is looked up by the index the map assigns without a bounds check
    function MultiDiracSum(nsites::Integer, zones::Vector{TS}, zonemap::ZM) where {TS<:AbstractDiracSum,ZM<:ZoneMap}
        length(zones) == nzones(zonemap) ||
            throw(ArgumentError("got $(length(zones)) zones for a zone map of $(nzones(zonemap))."))
        return new{TS,ZM}(nsites, zones, zonemap)
    end
end

MultiDiracSum(dsum::AbstractDiracSum, n_zones::Integer=defaultnzones()) =
    add!(_emptyzones(dsum, nsites(dsum), n_zones), dsum)

# splitting an already split sum re-zones it, so the zones are seeded from a zone and not from it
MultiDiracSum(msum::MultiDiracSum, n_zones::Integer=defaultnzones()) =
    add!(_emptyzones(first(zones(msum)), nsites(msum), n_zones), msum)

_emptyzones(seed::AbstractDiracSum, ns::Integer, n_zones::Integer) =
    MultiDiracSum(ns, [emptylike(seed) for _ in 1:n_zones], ZoneMap(termtype(seed), n_zones))

PropagationBase.storage(msum::MultiDiracSum) = msum.zones
is_spinful(msum::MultiDiracSum) = is_spinful(first(msum.zones))

"""
    MultiDiracPropagationCache(msum::MultiDiracSum)

Propagation cache of a `MultiDiracSum`: the propagation cache of every zone,
plus one outbox per zone -- itself a `MultiDiracSum` -- for the terms a gate
creates for zones it does not own on `PropagationBase`'s generic path (Dict
zones). There is no auxiliary sum on this level, every zone brings its own.

`boxes[z, p]` are the branch blocks of zone `z` for the lookup step
(`lookuptailmerge.jl`): block `b` holds `parent ⊻ branchmasks[b]` for the zone's
parents in ascending order, as its own array-backed sum, so a zone appends to it
with no count pass. The blocks keep their capacity from gate to gate; the live
length of each is what `_branchtobox!` returns. Two parities `p`, so that a zone
can fill its blocks for one gate while other zones still read its blocks of the
previous one (the fused sweep).
"""
struct MultiDiracPropagationCache{MS<:MultiDiracSum,ZC<:AbstractDiracPropagationCache,TS<:AbstractDiracSum} <: AbstractDiracPropagationCache
    msum::MS
    zonecaches::Vector{ZC}
    outboxes::Vector{MS}
    boxes::Matrix{Vector{TS}}
end

MultiDiracPropagationCache(msum::MultiDiracSum) = MultiDiracPropagationCache(
    msum, map(PropagationCache, zones(msum)), [similar(msum) for _ in 1:nzones(msum)],
    [eltype(zones(msum))[] for _ in 1:nzones(msum), _ in 1:2])

# zone z's blocks of parity p, at least nb of them; new blocks start empty and grow as written
function _blocks!(c::MultiDiracPropagationCache, z::Int, p::Int, nb::Int)
    blocks = c.boxes[z, p]
    while length(blocks) < nb
        push!(blocks, emptylike(zones(mainsum(c))[z]))
    end
    return blocks
end

PropagationBase.PropagationCache(msum::MultiDiracSum) = MultiDiracPropagationCache(msum)
PropagationBase.mainsum(c::MultiDiracPropagationCache) = c.msum
PropagationBase.auxsum(::MultiDiracPropagationCache) =
    throw(ArgumentError("MultiDiracPropagationCache does not have an auxiliary sum."))

# a propagation over arrays or zones keeps a worker pinned to every thread from the first gate to
# the last (PP's own `propagate!` loop does this for every array-backed cache; ours replaces that
# loop, so it does it here); every threaded pass then hands its tasks to them (`_eachtask`)
_gateloop(f::F, c::AbstractDiracPropagationCache, thread::Bool) where {F} = f()
_gateloop(f::F, c::Union{VectorDiracPropagationCache,MultiDiracPropagationCache}, thread::Bool) where {F} =
    thread ? withworkers(f) : f()
