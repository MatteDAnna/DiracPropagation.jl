"""
    DiracTransferMap{TT<:Integer}

A contiguous lookup table ("transfer map") for the conjugate action of a
fermionic gate on canonical Dirac strings, mirroring `PauliPropagation.TransferMap`

The map is indexed by the *restricted* Dirac term on the gate's sites,
compressed to local slots -- `restrict(x, sites)`, already an integer in
`0:4^k-1` (2 bits per slot) -- so `tmap[0]` is the image of the identity
column.

Each entry is `(wfull, sigmask, coeff)`: `wfull` is the output local term
already embedded onto the gate's actual sites, and `sigmask` is the
precomputed suffix-parity mask such that the full-string-dependent sign of
the branch is `(-1)^count_ones(p_rest & sigmask)` with `p_rest` the parity
vector of the untouched remainder. Dirac products are not XOR, so the
branch's cumulative-string trick does not transfer literally; this is the
analog of its μ/η split -- `coeff` carries the string-independent prefactor
and `sigmask` the folded pair of `reorder_sign`s (see `_suffix_parity`).

Storage is a "structure of arrays": `entries` holds all tuples contiguously
and `offsets` indexes where each column starts (`offsets[i] ..
offsets[i+1]-1` are the entries of the 0-based column `i-1`).

`wloc[e]` and `uloc[e]` are `diracweight` and `compute_unpaired` of
`entries[e]`'s `wfull`, precomputed here so the fused truncation in
`applytoall!` can reject a branch without building its output term (both
counts are additive over the gate-mask/remainder split; see `_flagandcount!`).
They live in their OWN arrays rather than widening the entry tuple: at 24-32
bytes an entry, `:nondiagonal`'s 886 of them already fill L1d, and the
fused pass 1 wants these two counts WITHOUT streaming the tuples. `Int8`
holds them -- both are bounded by the gate's arity, at most 4.

`wcolmax[i]`/`ucolmax[i]` are the largest `wloc`/`uloc` over the 0-based column
`i-1`, EXCLUDING its diagonal entry (which is never pruned). They exist purely
so the fused passes can skip the per-entry loop entirely on any column where
the budget already clears every branch -- the common case whenever the cutoff
is loose, which is exactly when the fused path would otherwise be a pure loss.

Built with `spin_weight=true` (and the two species masks), `wuloc`/`wdloc` and
`wucolmax`/`wdcolmax` are the same two structures once more per species --
`count_ones(wfull & upmask)` etc., with `upmask`/`dnmask` the given masks
truncated to `TT` and premasked to b-bits, kept so `applytoall!` can verify the
runtime masks match the ones baked in here. Without `spin_weight` (the default)
all four arrays are empty and the masks zero -- see `applytoall!`, which then
refuses the species cutoffs `max_weight_up`/`max_weight_dn`.

# The branch decomposition

`branchmasks` is `D \\ {0}`, the distinct values of `input ⊻ output` over the
WHOLE table, and `branchof[e]` says which one entry `e` realizes (`0` for the
diagonal). Every output of every column is `input ⊻ d` for one `d ∈ D`, and a
`d` occurs at most once per column, so `D` is a per-gate constant rather than a
per-column one -- see `lookupsortedtailmerge!` for what that buys.

`D` is what the splitting rule of PRA 111.042825 / arXiv 2510.23923 looks like
in this encoding: conjugation moves a string around a small XOR orbit. It has
two sources, and both are XOR-shaped -- `dmult`'s `f f† = 1 - n` branching,
which toggles whole modes (`0b11` at a site: `:densitydensity`'s two masks), and
the index swap of Tables I--II, which moves a ladder operator between shared
sites (`:hopping`'s creation-bit and annihilation-bit swaps). Measured sizes:
1 (`:density`), 4 (`:hopping`), 4 (`:givens`, the same three swaps), 3
(`:densitydensity`), 12 (`:densityhopping`), 26 (`:nondiagonal`), at any angle.

`xorsortable` records whether the tail CAN be laid out branch-major at all:
there is at least one branch, and every mask is cheap enough for
`PropagationBase`'s XOR passes. Whether it is WORTH it also depends on the
gate's sites -- see `_usexorbranch`, which is the single place that decides,
since `applytoall!`'s layout and `lookupsortedtailmerge!`'s sort must agree.
"""
struct DiracTransferMap{TT<:Integer}
    entries::Vector{Tuple{TT,TT,ComplexF64}}
    offsets::Vector{Int}
    wloc::Vector{Int8}
    uloc::Vector{Int8}
    wcolmax::Vector{Int8}
    ucolmax::Vector{Int8}
    wuloc::Vector{Int8}
    wdloc::Vector{Int8}
    wucolmax::Vector{Int8}
    wdcolmax::Vector{Int8}
    upmask::TT
    dnmask::TT
    spin_weight::Bool
    branchmasks::Vector{TT}
    branchof::Vector{Int8}
    xorsortable::Bool
end

"""
Above this many branch blocks the XOR path loses to the A-RUN sort -- but only
to that one. See `_usexorbranch`, which is where the cap is applied and where
the measurements are recorded; a gate the A-run sort cannot take ignores it.
"""
const _MAX_BRANCH_BLOCKS = 4

"""
    DiracTransferMap(columns; spin_weight=false, up_mask=nothing, dn_mask=nothing)

Build a `DiracTransferMap` from a dense vector of columns, where
`columns[i]` holds the entries of the 0-based column `i-1`.

With `spin_weight=true` both species masks are required (any integer type; only
the gate-width bits matter, so a global `spin_mask` is truncated with `% TT` --
the dropped high modes are ones the gate never touches) and the per-species
side arrays are precomputed alongside `wloc`/`wcolmax`, enabling the fused
`max_weight_up`/`max_weight_dn` truncation in `applytoall!`.
"""
function DiracTransferMap(columns::Vector{Vector{Tuple{TT,TT,ComplexF64}}};
    spin_weight::Bool=false, up_mask=nothing, dn_mask=nothing) where {TT<:Integer}
    total_entries = sum(length, columns; init=0)
    entries = Vector{Tuple{TT,TT,ComplexF64}}(undef, total_entries)
    offsets = Vector{Int}(undef, length(columns) + 1)
    wloc = Vector{Int8}(undef, total_entries)
    uloc = Vector{Int8}(undef, total_entries)
    wcolmax = zeros(Int8, length(columns))
    ucolmax = zeros(Int8, length(columns))
    branchof = Vector{Int8}(undef, total_entries)
    AM = alternatingmask(TT)

    spin_weight && (isnothing(up_mask) || isnothing(dn_mask)) &&
        throw(ArgumentError("spin_weight=true needs both up_mask and dn_mask"))
    upmask = spin_weight ? (up_mask % TT) & (AM << 1) : zero(TT)
    dnmask = spin_weight ? (dn_mask % TT) & (AM << 1) : zero(TT)
    wuloc = Vector{Int8}(undef, spin_weight ? total_entries : 0)
    wdloc = Vector{Int8}(undef, spin_weight ? total_entries : 0)
    wucolmax = zeros(Int8, spin_weight ? length(columns) : 0)
    wdcolmax = zeros(Int8, spin_weight ? length(columns) : 0)

    # a column's INPUT term is its diagonal entry's output (`_diagfirst!` guarantees
    # entry 1 is the diagonal and that every column has one), so `D` is readable off
    # the columns alone -- no need to be told the gate's sites here
    branchmasks = TT[]
    for column in columns, item in column
        d = xor(item[1], column[1][1])
        (iszero(d) || d in branchmasks) || push!(branchmasks, d)
    end
    sort!(branchmasks)

    next_entry = 1
    for (column_index, column) in enumerate(columns)
        offsets[column_index] = next_entry
        for (position, item) in enumerate(column)
            entries[next_entry] = item
            wfull = item[1]
            w = Int8(diracweight(wfull, AM))
            u = Int8(compute_unpaired(wfull, AM))
            wloc[next_entry] = w
            uloc[next_entry] = u
            d = xor(wfull, column[1][1])
            branchof[next_entry] = iszero(d) ? Int8(0) : Int8(searchsortedfirst(branchmasks, d))
            if spin_weight
                wu = Int8(count_ones(wfull & upmask))
                wd = Int8(count_ones(wfull & dnmask))
                wuloc[next_entry] = wu
                wdloc[next_entry] = wd
            end
            if position > 1   # entry 1 is the diagonal, never pruned (`_diagfirst!`)
                wcolmax[column_index] = max(wcolmax[column_index], w)
                ucolmax[column_index] = max(ucolmax[column_index], u)
                if spin_weight
                    wucolmax[column_index] = max(wucolmax[column_index], wu)
                    wdcolmax[column_index] = max(wdcolmax[column_index], wd)
                end
            end
            next_entry += 1
        end
    end
    offsets[end] = next_entry

    # `_maskgroups` is recomputed at merge time in the OBSERVABLE's integer type (its
    # `above` masks are width-dependent, and TT here is only as wide as the gate's top
    # site); this is the cheap yes/no, which cannot change with the width
    xorsortable = !isempty(branchmasks) &&
                  all(m -> PropagationBase._maskgroups(m) !== nothing, branchmasks)

    return DiracTransferMap{TT}(entries, offsets, wloc, uloc, wcolmax, ucolmax,
        wuloc, wdloc, wucolmax, wdcolmax, upmask, dnmask, spin_weight,
        branchmasks, branchof, xorsortable)
end

ncolumns(tmap::DiracTransferMap) = length(tmap.offsets) - 1
Base.length(tmap::DiracTransferMap) = length(tmap.entries)

nbranches(tmap::DiracTransferMap) = length(tmap.branchmasks)

Base.show(io::IO, tmap::DiracTransferMap) =
    print(io, "DiracTransferMap($(ncolumns(tmap)) columns, $(length(tmap)) entries)")
