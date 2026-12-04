"""
    truncatediracweight(x::TT, alt_mask::TT, max_weight::Real)

Return `true` if the weight of the Dirac string `x` (see `diracweight`,
`alt_mask` being `alternatingmask(TT)`) exceeds `max_weight`.
"""
truncatediracweight(x::TT, alt_mask::TT, max_weight::Real) where {TT<:Integer} =
    diracweight(x, alt_mask) > max_weight

truncatediracweight(x::TT, alt_mask::TT, species_mask::TT, max_weight::Real) where {TT<:Integer} =
    diracweight(x, alt_mask, species_mask) > max_weight

# ponytail: local stand-in for PauliPropagation.truncatemincoeff until
# SparqleSim/PauliPropagation.jl#179 lands -- `abs(::Complex)` goes through the
# overflow-safe `hypot`, ~12x the cost of comparing the squares, and this predicate runs
# on every term of every truncation pass (~3% of wall in the t0.jl profiles). Delete both
# methods and call `truncatemincoeff` again once the dependency is bumped.
_truncatemincoeff(coeff::Complex, min_abs_coeff::Real) = abs2(coeff) < min_abs_coeff^2
_truncatemincoeff(coeff, min_abs_coeff::Real) = PauliPropagation.truncatemincoeff(coeff, min_abs_coeff)


"""
    compute_unpaired(x::TT, alt_mask::TT) -> Int

The number of modes of `x` holding a lone `f_k` or `f_k†` rather than `I` or
`n_k` -- i.e. the modes whose a- and b-bits differ. The popcount of exactly
what `isdiagonal` tests, so `compute_unpaired(x, alternatingmask(TT)) == 0`
iff `isdiagonal(x)`.

The shift and the mask must agree: `>> 1` brings each b-bit down onto its own
mode's a-bit at an even position, which is what `alt_mask` selects. Shifting
the other way (`<< 1` with `alt_mask`) xors mode `k` against mode `k-1`.
"""
compute_unpaired(x::TT, alt_mask::TT) where {TT<:Integer} =
    count_ones(xor(x, x >> 1) & alt_mask)

"""
    truncateunpairedweight(x::TT, alt_mask::TT, max_unpaired::Real)

Return `true` if `x` has more unpaired modes (see `compute_unpaired`) than
`max_unpaired`.
"""
truncateunpairedweight(x::TT, alt_mask::TT, max_unpaired::Real) where {TT<:Integer} =
    compute_unpaired(x, alt_mask) > max_unpaired

"""
    truncate!(dsum::AbstractDiracSum; max_weight=Inf, min_abs_coeff=0.0, max_unpaired=Inf, customtruncfunc=nothing, kwargs...)
    truncate!(prop_cache::AbstractDiracPropagationCache; max_weight=Inf, min_abs_coeff=0.0, max_unpaired=Inf, customtruncfunc=nothing, kwargs...)

Truncate a Dirac sum (or propagation cache) in-place, removing every Dirac
string for which one of the following truncations applies:
- `min_abs_coeff`: the absolute value of the coefficient is smaller than `min_abs_coeff`
- `max_weight`: the weight of the string (see `diracweight`) exceeds `max_weight`
- `max_unpaired`: the number of modes holding a lone `f_k`/`f_k†` (see
  `compute_unpaired`) exceeds `max_unpaired`. Unlike `max_weight`, this count
  is NOT monotone under the elementary unitaries -- a truncated term can map
  back below the cutoff -- so this is an uncontrolled approximation, not an
  exact one. Converge results in `max_unpaired` rather than trusting a cutoff.
- `max_weight_up` / `max_weight_dn`: the weight restricted to `up_mask` / `dn_mask`
  (see `spin_mask`) exceeds the cutoff -- exact for a state with that many particles per species
- `customtruncfunc`: a custom function with signature
  `customtruncfunc(x, coeff)::Bool`, returning `true` if the string should be truncated

A method extension of `PropagationBase.truncate!` (kwarg names are its
conventions): the predicate is built here, the storage-aware `filter!` is
the generic `truncate!(truncfunc, dobj)`.
"""
function PropagationBase.truncate!(
    dobj::Union{AbstractDiracSum,AbstractDiracPropagationCache};
    max_weight::Real=Inf, min_abs_coeff::Real=0.0, max_unpaired::Real=Inf, AM=nothing,
    max_weight_up::Real=Inf, max_weight_dn::Real=Inf, up_mask=nothing, dn_mask=nothing,
    customtruncfunc=nothing, kwargs...
)
    if isnothing(AM)
        AM = alternatingmask(termtype(dobj))
    end

    # A species mask is routinely built for a NARROWER type than the sum's terms --
    # `spin_mask` sizes itself from the mode count, while the sum may carry a wider
    # `termtype` -- and `truncatediracweight` wants all three the same type. Widening is
    # what a species mask wants (unlike the alternating mask, whose high bits must be set):
    # the extra high modes are simply not in the species, so a clear bit is the right answer.
    TT = typeof(AM)
    upm = max_weight_up < Inf ? convert(TT, up_mask) : zero(TT)
    dnm = max_weight_dn < Inf ? convert(TT, dn_mask) : zero(TT)

    function truncfunc(x, coeff)
        is_truncated = false
        if _truncatemincoeff(coeff, min_abs_coeff)
            is_truncated = true
        elseif max_weight < Inf && truncatediracweight(x, AM, max_weight)
            is_truncated = true
        elseif max_weight_up < Inf && truncatediracweight(x, AM, upm, max_weight_up)
            is_truncated = true
        elseif max_weight_dn < Inf && truncatediracweight(x, AM, dnm, max_weight_dn)
            is_truncated = true
        elseif max_unpaired < Inf && truncateunpairedweight(x, AM, max_unpaired)
            is_truncated = true
        elseif !isnothing(customtruncfunc) && customtruncfunc(x, coeff)
            is_truncated = true
        end
        return is_truncated
    end

    # upstream (PauliPropagation `filterviaflags!` -> `flagstoindices!` -> `AK.accumulate!`):
    # the Bool -> Int copy ahead of the parallel scan runs serially on the calling task
    # (~7% of the main-task samples in the t0.jl profiles)
    return truncate!(truncfunc, dobj; kwargs...)
end
