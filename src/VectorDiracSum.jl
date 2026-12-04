# ------------------------------------------------------------------ #
#              VectorDiracSum: array-backed term container             #
# ------------------------------------------------------------------ #

"""
    VectorDiracSum{TV,CV}

Array-backed `AbstractDiracSum`: paired `terms`/`coeffs` vectors, mirroring
`VectorMajoranaSum`/`VectorPauliSum`. `storage` returns the `(terms, coeffs)`
tuple, which routes every container generic through `PropagationBase`'s
`ArrayStorage` path (`getcoeff` binary-searches the sorted prefix, `merge!`
sort-dedups, `truncate!` flag-filters, ...). The container type parameters
`TV`/`CV` (not element types) keep GPU arrays substitutable.
"""
mutable struct VectorDiracSum{TV,CV} <: AbstractDiracSum
    nsites::Int
    is_spinful::Bool
    terms::TV
    coeffs::CV
    # number of leading terms known sorted by integer value and duplicate-free; 0 is always safe
    _terms_sorted::Int

    function VectorDiracSum(nsites::Int, is_spinful::Bool, terms::TV, coeffs::CV,
        terms_sorted::Int=0) where {TV,CV}
        length(terms) == length(coeffs) ||
            throw(ArgumentError("terms and coeffs must have the same length"))
        0 <= terms_sorted <= length(terms) ||
            throw(ArgumentError("sorted prefix out of range"))
        return new{TV,CV}(nsites, is_spinful, terms, coeffs, terms_sorted)
    end
end

PropagationBase.storage(vds::VectorDiracSum) = (vds.terms, vds.coeffs)
PropagationBase.sortedprefix(vds::VectorDiracSum) = vds._terms_sorted
PropagationBase.setsortedprefix!(vds::VectorDiracSum, n::Int) = (vds._terms_sorted = n; vds)

# same-capacity UNINITIALIZED vectors: the cache needs aux at main's capacity,
# so the generic deepcopy-then-empty `similar` would break it
Base.similar(vds::VectorDiracSum) =
    VectorDiracSum(vds.nsites, vds.is_spinful, similar(vds.terms), similar(vds.coeffs))

# the generic `emptylike` builds `TS(nsites, storage...)`, which has no slot for `is_spinful`
PropagationBase.emptylike(vds::VectorDiracSum) =
    VectorDiracSum(vds.nsites, vds.is_spinful, empty(vds.terms), empty(vds.coeffs))

function Base.resize!(vds::VectorDiracSum, n::Int)
    # plain `resize!`: realloc extends a large block in place (no copy, no transient second copy), which
    # beats PP's striped copy into a fresh array -- measured on the single-vector stripe at 1e7 terms,
    # 6.4 -> 7.7 s per step and 4.0 -> 5.3 GB with `_resizearray` plus uninitialized scratch regrowth
    resize!(vds.terms, n)
    resize!(vds.coeffs, n)
    setsortedprefix!(vds, min(sortedprefix(vds), n))  # clamp on shrink, no-op on grow
    return vds
end

"""
    VectorDiracSum(ds::DiracSum)

Array-backed copy of a Dict-backed sum (duplicate-free by construction, but
in Dict order, so the sorted prefix starts at 0).
"""
VectorDiracSum(ds::DiracSum) =
    VectorDiracSum(ds.nsites, ds.is_spinful, collect(keys(ds.terms)), collect(values(ds.terms)))
