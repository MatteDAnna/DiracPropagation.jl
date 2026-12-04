"""
Spinful-fermion convenience layer for the Hubbard model, mirroring the
`is_spinful` convention used by `MajoranaPropagation`.

`DiracString`/`FGateLookup`/`propagate!` already operate on abstract fermionic
*modes* (1..n) with no notion of "site" or "spin" baked in, so none of the
validated core needs to change. Spinful support is just a (site, spin) ->
mode index convention on top:

    site k, spin :up   -> mode 2k-1
    site k, spin :down -> mode 2k

(For spinless fermions, `spin` is ignored and mode == site, i.e. this
reduces to the spinless convention used everywhere else in this package.)

This mirrors `MajoranaPropagation`'s `nfermions(ms) = is_spinful ? 2*nsites
: nsites` doubling, applied here to fermionic modes instead of Majoranas.
"""

"Number of fermionic modes for `nsites` sites (`2*nsites` if `spinful`)."
nmodes(nsites::Integer; spinful::Bool=false) = spinful ? 2 * nsites : nsites

"""
    mode_index(site, spin=:up; spinful=false)

Map a physical (site, spin) pair to the flat fermionic-mode index used by
`DiracString`/`FGateLookup`. For spinless fermions (`spinful=false`), `spin` is
ignored and the mode index is just `site`.
"""
function mode_index(site::Integer, spin::Symbol=:up; spinful::Bool=false)
    spinful || return Int(site)
    spin === :up   && return 2 * site - 1
    spin === :down && return 2 * site
    throw(ArgumentError("spin must be :up or :down, got $spin"))
end

"""
    spin_mask(nsites, spin; spinful=true)

Term-space bitmask (2 bits per mode, see `sitemask`) over the
full `nmodes(nsites; spinful)`-mode space selecting every mode belonging to
`spin` (`:up` or `:down`). For a circuit built entirely from same-spin
hopping/density gates plus cross-spin density-density gates (i.e.
`hubbard_chain`'s structure), `weight(v, spin_mask(nsites,:up))` and
`weight(v, spin_mask(nsites,:down))` are each individually non-decreasing
under Heisenberg conjugation (see FermionicPropagation's `test_spin_weight_monotonicity.jl`) -- the
two conserved spin-sector particle numbers can therefore be tracked
separately from their combined total.

Accumulated in the term integer type rather than `Int`: at 2 bits per mode
an `Int` mask would overflow at mode index 32.
"""
function spin_mask(nsites::Integer, spin::Symbol; spinful::Bool=true)
    nm = nmodes(nsites; spinful=spinful)
    return sitemask(getinttype(nm), (mode_index(site, spin; spinful=spinful) for site in 1:nsites))
end

# ------------------------------------------------------------------ #
#                       spin-aware gate builders                       #
# ------------------------------------------------------------------ #

"Hopping gate with angle `theta` between `site_i` and `site_j`, same spin sector (`:hopup`/`:hopdn` analogue). Extra kwargs (`spin_weight`, `up_mask`, `dn_mask`) go to `FGateLookup`."
spin_hopping(theta::Real, site_i::Integer, site_j::Integer, spin::Symbol=:up; spinful::Bool=false, kwargs...) =
    FGateLookup(:hopping, (mode_index(site_i, spin; spinful=spinful), mode_index(site_j, spin; spinful=spinful)), theta; kwargs...)

"Density-density gate with angle `theta` between (`site_i`,`spin_i`) and (`site_j`,`spin_j`). Extra kwargs go to `FGateLookup`."
spin_densitydensity(theta::Real, site_i::Integer, spin_i::Symbol, site_j::Integer, spin_j::Symbol; spinful::Bool=true, kwargs...) =
    FGateLookup(:densitydensity,
        (mode_index(site_i, spin_i; spinful=spinful), mode_index(site_j, spin_j; spinful=spinful)), theta; kwargs...)

"On-site Hubbard interaction U n_{i,up} n_{i,down} with angle `theta` (the `:nupndn` term)."
hubbard_U(theta::Real, site::Integer; spinful::Bool=true, kwargs...) = spin_densitydensity(theta, site, :up, site, :down; spinful=spinful, kwargs...)

# ------------------------------------------------------------------ #
#                    a small Hubbard-chain circuit builder              #
# ------------------------------------------------------------------ #

"""
    hubbard_chain(nsites, topo, t, U, dt; spin_weight=false)

One Trotter layer of the Hubbard model on `nsites` sites: hopping (angle
`-t*dt`) along every bond of `topo` in both spin sectors, followed by the
on-site interaction (angle `U*dt`) at every site. `topo` is any iterable of
site pairs, e.g. PauliPropagation's `rectanglebricktopology`. Returns
`circuit::Vector{FGateLookup}` with the angles baked in, spinful
throughout -- repeat the layer (sharing the gate objects, so their tables
build once) for more Trotter steps.

`spin_weight=true` builds every gate table with the per-spin-sector local
weights baked in (masks from `spin_mask(nsites, :up/:down)`), as required to
propagate the vector backend with `max_weight_up`/`max_weight_dn`.
"""
function hubbard_chain(nsites::Integer, topo, t::Real, U::Real, dt::Real; spin_weight::Bool=false)
    up_mask = spin_weight ? spin_mask(nsites, :up) : nothing
    dn_mask = spin_weight ? spin_mask(nsites, :down) : nothing
    circuit = FGateLookup[]

    for (i, j) in topo, spin in (:up, :down)
        push!(circuit, spin_hopping(-t * dt, i, j, spin; spinful=true, spin_weight, up_mask, dn_mask))
    end
    for i in 1:nsites
        push!(circuit, hubbard_U(U * dt, i; spinful=true, spin_weight, up_mask, dn_mask))
    end
    return circuit
end
