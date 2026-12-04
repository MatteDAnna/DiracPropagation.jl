"""
    AbstractDiracPropagationCache <: PropagationBase.AbstractPropagationCache

Supertype of Dirac propagation caches, mirroring
`AbstractMajoranaPropagationCache`. `swapsums!`, `copyswapsums!`, `extractsum!`,
`length`, `isempty` all come from the `AbstractPropagationCache` generics
via the accessors below.
"""
abstract type AbstractDiracPropagationCache <: PropagationBase.AbstractPropagationCache end

# the vector cache names its sums `main`/`aux`; the accessors live on the
# abstract type (MP does the same)
PropagationBase.mainsum(c::AbstractDiracPropagationCache) = c.main
PropagationBase.auxsum(c::AbstractDiracPropagationCache) = c.aux
PropagationBase.setmainsum!(c::AbstractDiracPropagationCache, ds::AbstractDiracSum) = (c.main = ds; c)
PropagationBase.setauxsum!(c::AbstractDiracPropagationCache, ds::AbstractDiracSum) = (c.aux = ds; c)

"""
    VectorDiracPropagationCache(state::VectorDiracSum)

Array-backed propagation cache, mirroring
`VectorPauliPropagationCache`: over-allocated `main`/`aux` sums plus
`flags`/`indices` scratch for `PropagationBase`'s vector kernels (`merge!`,
`truncate!`/`filterviaflags!`), all four arrays held at the same capacity by
`PropagationBase`'s generic `resize!`. Only `1:active_size` of `main` is live.
"""
mutable struct VectorDiracPropagationCache{VDS<:VectorDiracSum,VB,VI} <: AbstractDiracPropagationCache
    main::VDS
    aux::VDS
    flags::VB
    indices::VI
    active_size::Int
end

VectorDiracPropagationCache(vds::VectorDiracSum) = VectorDiracPropagationCache(
    vds, similar(vds), similar(vds.terms, Bool), similar(vds.terms, Int), length(vds))

PropagationBase.PropagationCache(vds::VectorDiracSum) = VectorDiracPropagationCache(vds)

PropagationBase.activesize(c::VectorDiracPropagationCache) = c.active_size
PropagationBase.setactivesize!(c::VectorDiracPropagationCache, n::Int) = (c.active_size = n; c)
PropagationBase.flags(c::VectorDiracPropagationCache) = c.flags
PropagationBase.indices(c::VectorDiracPropagationCache) = c.indices

"""
The live region as a `VectorDiracSum`, sharing the cache's arrays rather than
copying them -- `PropagationBase`'s hook for handing the current state to a
consumer that speaks term sums. Mirrors `activesum(::VectorPauliPropagationCache)`, sorted prefix and all: it
is clamped to the active size, since a prefix reaching past it can only mean
the two got out of step and 0 is the safe answer.
"""
function PropagationBase.activesum(c::VectorDiracPropagationCache)
    n_sorted = sortedprefix(mainsum(c))
    n_active = activesize(c)
    return VectorDiracSum(nsites(c), is_spinful(c), activeterms(c), activecoeffs(c),
        n_sorted > n_active ? 0 : n_sorted)
end

# `nsites` already reaches through in PropagationBase; `is_spinful` is ours
is_spinful(c::AbstractDiracPropagationCache) = is_spinful(mainsum(c))
