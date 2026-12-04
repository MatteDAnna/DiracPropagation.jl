"""
BCH lookup tables for the Heisenberg-picture conjugation of canonical Dirac
strings under four elementary unitaries:

    hopping(i,j,θ)        = exp(iθ (f_i† f_j + f_j† f_i))
    givens(i,j,θ)         = exp(θ (f_i† f_j - f_j† f_i))     (real Givens rotation, = exp(iθH), H = -i(f_i†f_j - f_j†f_i))
    density(i,θ)          = exp(iθ f_i† f_i)
    densitydensity(i,j,θ) = exp(iθ n_i n_j)
    nondiagonal(p,q,r,s,θ) = exp(iθ (f_p†f_q†f_r f_s + f_s†f_r†f_q f_p))

Each unitary only acts non-trivially on 1, 2, or (for :nondiagonal) 4
sites, so (per Sec. 5.3 of the reference notes) the table never needs to
know about the rest of the string: it only records how each of the 4
possible local states {I, f†, f, n} per touched site maps under
conjugation.

The single-ladder-operator BCH identities (eqs. 98,109,110,116,117,133-140
of the notes) are taken as "atoms"; the evolved value of a composite local
state such as n_k = f_k† f_k is obtained by *multiplying* the evolved
atoms with `DiracAlgebra`'s `dmult` (exactly the multiplication routine built
above), rather than being re-derived by hand. This is what lets the
table-building code stay short and correct-by-construction.
"""

# a local single-site state is encoded as (a,b) ∈ {(0,0)=I,(1,0)=f†,(0,1)=f,(1,1)=n}
# (`localstate` reads this pair off a term; it lives in DiracDataTypes)
const STATES = ((0, 0), (1, 0), (0, 1), (1, 1))

_id_terms(n::Int) = [(one(ComplexF64), zero(getinttype(n)))]

# `_combine`/`_scale` (term-list sum and scaling) live in DiracAlgebra.jl

"""
    _evolved_local(state, cdag_atom, c_atom, n)

Evolved form of the local single-site state `state` ∈ STATES, given the
evolved forms `cdag_atom`/`c_atom` of f_slot† and f_slot. `n_slot = f_slot†
f_slot` is obtained by multiplying the two atoms (never re-derived by hand).
"""
function _evolved_local(state::Tuple{Int,Int}, cdag_atom, c_atom, n::Int)
    state == (0, 0) && return _id_terms(n)
    state == (1, 0) && return cdag_atom
    state == (0, 1) && return c_atom
    return dmult(cdag_atom, c_atom)   # state == (1,1), i.e. n_slot
end

# ------------------------------------------------------------------ #
#                     BCH atoms for each gate type                    #
# ------------------------------------------------------------------ #

"eqs. (98) and (109): hopping between local slots 1 (=i) and 2 (=j)."
function _hopping_atoms(theta::Real, n::Int)
    cv, sv = cos(theta), sin(theta)
    cdag1 = [(complex(cv), creation(n, 1)), (1im * sv, creation(n, 2))]
    cdag2 = [(complex(cv), creation(n, 2)), (1im * sv, creation(n, 1))]
    c1 = [(complex(cv), annihilation(n, 1)), (-1im * sv, annihilation(n, 2))]
    c2 = [(complex(cv), annihilation(n, 2)), (-1im * sv, annihilation(n, 1))]
    return cdag1, cdag2, c1, c2
end

"""
Real Givens rotation `exp(θK)`, `K = f_1†f_2 - f_2†f_1`, between local slots 1 (=i)
and 2 (=j). From `[K, f_1†] = -f_2†` and `[K, f_2†] = f_1†` (and the adjoints):
`U f_1† U† = cosθ f_1† - sinθ f_2†`, `U f_2† U† = cosθ f_2† + sinθ f_1†` -- the
hopping atoms with the imaginary mixing amplitude made real, which is what
`e^{iπ/2 n_2} · hopping(θ) · e^{-iπ/2 n_2}` does (FermionicPropagation's test_givens.jl pins the two
constructions against each other).
"""
function _givens_atoms(theta::Real, n::Int)
    cv, sv = cos(theta), sin(theta)
    cdag1 = [(complex(cv), creation(n, 1)), (complex(-sv), creation(n, 2))]
    cdag2 = [(complex(cv), creation(n, 2)), (complex(sv), creation(n, 1))]
    c1 = [(complex(cv), annihilation(n, 1)), (complex(-sv), annihilation(n, 2))]
    c2 = [(complex(cv), annihilation(n, 2)), (complex(sv), annihilation(n, 1))]
    return cdag1, cdag2, c1, c2
end

"eqs. (110) and (116): on-site density/phase term at local slot 1 (=i)."
function _density_atoms(theta::Real, n::Int)
    cdag1 = [(exp(1im * theta), creation(n, 1))]
    c1 = [(exp(-1im * theta), annihilation(n, 1))]
    return cdag1, c1
end

"eq. (117) (and its h.c.): density-density interaction between slots 1 (=i), 2 (=j)."
function _densitydensity_atoms(theta::Real, n::Int)
    ep, em = exp(1im * theta) - 1, exp(-1im * theta) - 1
    f1dag_n2 = dmult([(one(ComplexF64), creation(n, 1))], [(one(ComplexF64), numberop(n, 2))])
    f2dag_n1 = dmult([(one(ComplexF64), creation(n, 2))], [(one(ComplexF64), numberop(n, 1))])
    f1_n2 = dmult([(one(ComplexF64), annihilation(n, 1))], [(one(ComplexF64), numberop(n, 2))])
    f2_n1 = dmult([(one(ComplexF64), annihilation(n, 2))], [(one(ComplexF64), numberop(n, 1))])

    cdag1 = _combine([(one(ComplexF64), creation(n, 1))], _scale(f1dag_n2, ep))
    cdag2 = _combine([(one(ComplexF64), creation(n, 2))], _scale(f2dag_n1, ep))
    c1 = _combine([(one(ComplexF64), annihilation(n, 1))], _scale(f1_n2, em))
    c2 = _combine([(one(ComplexF64), annihilation(n, 2))], _scale(f2_n1, em))
    return cdag1, cdag2, c1, c2
end

_creation_l(n, slot) = [(one(ComplexF64), creation(n, slot))]
_annihilation_l(n, slot) = [(one(ComplexF64), annihilation(n, slot))]
_number_l(n, slot) = [(one(ComplexF64), numberop(n, slot))]
_not_number_l(n, slot) = _combine(_id_terms(n), _scale(_number_l(n, slot), -1.0))

"""
eqs. (133)-(140): the non-diagonal interaction term
`exp(iθ(f_p†f_q†f_r f_s + f_s†f_r†f_q f_p))`, generalized to an arbitrary
assignment of the 4 roles (p,q,r,s) onto the 4 local slots (which are
always in ascending-site order): `slot_p` is the local slot number playing
the role of `p`, etc. -- `(slot_p,slot_q,slot_r,slot_s)` is a permutation
of `(1,2,3,4)`. This lets the table be built once per *relative order* of
(p,q,r,s) and reused for any actual site quadruple sharing that order,
exactly as `min`/`max` lets the 2-site tables above be reused for any
(i,j).

Returns the 8 atoms as a NamedTuple `(cdag_p, cdag_q, cdag_r, cdag_s,
c_p, c_q, c_r, c_s)`.
"""
function _nondiag_atoms(theta::Real, n::Int, slot_p::Int, slot_q::Int, slot_r::Int, slot_s::Int)
    cv, sv = cos(theta), sin(theta)

    # n_a(1-n_b)(1-n_c) + (1-n_a) n_b n_c
    bracket(a, b, c) = _combine(
        dmult(dmult(_number_l(n, a), _not_number_l(n, b)), _not_number_l(n, c)),
        dmult(dmult(_not_number_l(n, a), _number_l(n, b)), _number_l(n, c)),
    )

    br_p = bracket(slot_q, slot_r, slot_s)
    br_q = bracket(slot_p, slot_r, slot_s)
    br_s = bracket(slot_r, slot_q, slot_p)
    br_r = bracket(slot_s, slot_q, slot_p)

    # eq. (133)-(136): creation operators
    cross_pdag = dmult(dmult(_creation_l(n, slot_s), _creation_l(n, slot_r)), _annihilation_l(n, slot_q))
    cross_qdag = dmult(dmult(_creation_l(n, slot_s), _creation_l(n, slot_r)), _annihilation_l(n, slot_p))
    cross_sdag = dmult(dmult(_creation_l(n, slot_p), _creation_l(n, slot_q)), _annihilation_l(n, slot_r))
    cross_rdag = dmult(dmult(_creation_l(n, slot_p), _creation_l(n, slot_q)), _annihilation_l(n, slot_s))

    # NOTE: the bracket in eqs. (133)-(140) is always multiplied by the
    # "self" operator (f_p† for cdag_p, f_p for c_p, etc.) -- it is
    # (cosθ-1) * f_p† * [bracket], not (cosθ-1) * [bracket] alone.
    cdag_p = _combine(_creation_l(n, slot_p), _scale(cross_pdag, 1im * sv),
        _scale(dmult(_creation_l(n, slot_p), br_p), cv - 1))
    cdag_q = _combine(_creation_l(n, slot_q), _scale(cross_qdag, -1im * sv),
        _scale(dmult(_creation_l(n, slot_q), br_q), cv - 1))
    cdag_s = _combine(_creation_l(n, slot_s), _scale(cross_sdag, 1im * sv),
        _scale(dmult(_creation_l(n, slot_s), br_s), cv - 1))
    cdag_r = _combine(_creation_l(n, slot_r), _scale(cross_rdag, -1im * sv),
        _scale(dmult(_creation_l(n, slot_r), br_r), cv - 1))

    # eq. (137)-(140): annihilation operators
    cross_p = dmult(dmult(_creation_l(n, slot_q), _annihilation_l(n, slot_r)), _annihilation_l(n, slot_s))
    cross_q = dmult(dmult(_creation_l(n, slot_p), _annihilation_l(n, slot_r)), _annihilation_l(n, slot_s))
    cross_s = dmult(dmult(_creation_l(n, slot_r), _annihilation_l(n, slot_q)), _annihilation_l(n, slot_p))
    cross_r = dmult(dmult(_creation_l(n, slot_s), _annihilation_l(n, slot_q)), _annihilation_l(n, slot_p))

    c_p = _combine(_annihilation_l(n, slot_p), _scale(cross_p, -1im * sv),
        _scale(dmult(_annihilation_l(n, slot_p), br_p), cv - 1))
    c_q = _combine(_annihilation_l(n, slot_q), _scale(cross_q, 1im * sv),
        _scale(dmult(_annihilation_l(n, slot_q), br_q), cv - 1))
    c_s = _combine(_annihilation_l(n, slot_s), _scale(cross_s, -1im * sv),
        _scale(dmult(_annihilation_l(n, slot_s), br_s), cv - 1))
    c_r = _combine(_annihilation_l(n, slot_r), _scale(cross_r, 1im * sv),
        _scale(dmult(_annihilation_l(n, slot_r), br_r), cv - 1))

    return (; cdag_p, cdag_q, cdag_r, cdag_s, c_p, c_q, c_r, c_s)
end

"""
The unitary `U_hop(φ) = exp(iφ(f_i†f_j+f_j†f_i))` as an OPERATOR (not a
conjugation) on local slots `i,j`:

    U_hop(φ) = 1 + (cosφ-1)(n_i+n_j) - 2(cosφ-1) n_i n_j + i sinφ (f_i†f_j+f_j†f_i)

(verified against `exp(iφ·generator)` directly). This closed form exists
because the hopping generator acts as identity on the 0- and 2-particle
sectors of {i,j} and as a 2-level rotation on the 1-particle sector.
"""
function _hop_unitary_terms(phi::Real, n::Int, slot_i::Int, slot_j::Int)
    cv, sv = cos(phi), sin(phi)
    ni = [(one(ComplexF64), numberop(n, slot_i))]
    nj = [(one(ComplexF64), numberop(n, slot_j))]
    ninj = dmult(ni, nj)
    cross = _combine(
        dmult(_creation_l(n, slot_i), _annihilation_l(n, slot_j)),
        dmult(_creation_l(n, slot_j), _annihilation_l(n, slot_i)),
    )
    return _combine(_id_terms(n), _scale(_combine(ni, nj), cv - 1), _scale(ninj, -2 * (cv - 1)), _scale(cross, 1im * sv))
end

"""
BCH atoms for the controlled-hopping ("density-dressed hopping") term
`exp(iθ·(-n_p(f_i†f_j+f_j†f_i)))` -- the degenerate limit of the
non-diagonal term at p=r (control site `p`, hopping pair `i,j`; see
`FGateLookup`'s docstring). Since `n_p` is a projector that commutes with the
hopping generator on `i,j` (disjoint sites), `U = (1-n_p) + n_p·U_hop(-θ)`,
which gives each atom in closed form:

    evolved(f_p†) = U_hop(-θ) · f_p†
    evolved(f_p)  = f_p · U_hop(θ)
    evolved(f_i†) = (1-n_p)·f_i† + n_p·[U_hop(-θ) f_i† U_hop(-θ)†]   (the bracket is eq. 98 at angle -θ)
    evolved(f_i)  = (1-n_p)·f_i  + n_p·[U_hop(-θ) f_i  U_hop(-θ)†]   (the bracket is eq. 109 at angle -θ)

and symmetrically for j. All built via `dmult`/`_combine`/`_scale`
composition of already-derived pieces, not hand-expanded, and every piece
is separately verified against exact diagonalization in
FermionicPropagation's test_densityhopping.jl.
"""
function _densityhopping_atoms(theta::Real, n::Int, slot_p::Int, slot_i::Int, slot_j::Int)
    cv, sv = cos(theta), sin(theta)

    uhop_neg = _hop_unitary_terms(-theta, n, slot_i, slot_j)
    uhop_pos = _hop_unitary_terms(theta, n, slot_i, slot_j)

    cdag_p = dmult(uhop_neg, _creation_l(n, slot_p))
    c_p = dmult(_annihilation_l(n, slot_p), uhop_pos)

    id_minus_np = _combine(_id_terms(n), _scale([(one(ComplexF64), numberop(n, slot_p))], -1.0))
    np = [(one(ComplexF64), numberop(n, slot_p))]

    # eq. 98 / eq. 109 (ordinary hopping conjugation) evaluated at angle -θ
    hopconj_idag(self, other) = [(complex(cv), creation(n, self)), (-1im * sv, creation(n, other))]
    hopconj_i(self, other) = [(complex(cv), annihilation(n, self)), (1im * sv, annihilation(n, other))]

    cdag_i = _combine(dmult(id_minus_np, _creation_l(n, slot_i)), dmult(np, hopconj_idag(slot_i, slot_j)))
    cdag_j = _combine(dmult(id_minus_np, _creation_l(n, slot_j)), dmult(np, hopconj_idag(slot_j, slot_i)))
    c_i = _combine(dmult(id_minus_np, _annihilation_l(n, slot_i)), dmult(np, hopconj_i(slot_i, slot_j)))
    c_j = _combine(dmult(id_minus_np, _annihilation_l(n, slot_j)), dmult(np, hopconj_i(slot_j, slot_i)))

    return (; cdag_p, c_p, cdag_i, c_i, cdag_j, c_j)
end

# ------------------------------------------------------------------ #
#                          table construction                         #
# ------------------------------------------------------------------ #

"""
    build_lookup_table(kind::Symbol, theta::Real; perm::NTuple{4,Int}=(1,2,3,4))

Build the BCH lookup table for `kind ∈ (:hopping, :density, :densitydensity,
:nondiagonal, :densityhopping, :givens)` at rotation angle `theta`.

* `:hopping`, `:densitydensity`, `:givens` -> `Dict{Tuple{state,state}, Vector{(coeff,term)}}`
  keyed by the (local slot 1, local slot 2) input states, terms
  living on a 2-site local system (slot 1 = site i, slot 2 = site j).
  `:givens` is antisymmetric in (i,j): the caller flips the sign of `theta`
  when its roles sit on the slots in reverse order (see `FGateLookup`).
* `:density` -> `Dict{state, Vector{(coeff,term)}}` keyed by the
  local slot-1 input state, terms living on a 1-site local system.
* `:nondiagonal` -> `Dict{NTuple{4,state}, Vector{(coeff,term)}}`
  keyed by the 4 local input states at slots 1..4 (always in ascending
  actual-site order); terms live on a 4-site local system.
  `perm = (slot_p,slot_q,slot_r,slot_s)` says which local slot plays which
  physical role in `exp(iθ(f_p†f_q†f_rf_s+h.c.))` -- pass the identity
  `(1,2,3,4)` when the caller's (p,q,r,s) already increase in that order.
* `:densityhopping` -> `Dict{NTuple{3,state}, Vector{(coeff,term)}}`
  keyed by the 3 local input states at slots 1..3 (ascending actual-site
  order); terms live on a 3-site local system. `perm3 =
  (slot_control,slot_i,slot_j)` says which local slot plays which role in
  `exp(iθ·(-n_control(f_i†f_j+f_j†f_i)))`.
"""
function build_lookup_table(kind::Symbol, theta::Real;
    perm::NTuple{4,Int}=(1, 2, 3, 4), perm3::NTuple{3,Int}=(1, 2, 3))
    if kind === :hopping || kind === :densitydensity || kind === :givens
        n = 2
        cdag1, cdag2, c1, c2 = kind === :hopping ? _hopping_atoms(theta, n) :
                               kind === :densitydensity ? _densitydensity_atoms(theta, n) : _givens_atoms(theta, n)
        TT = getinttype(n)
        table = Dict{Tuple{Tuple{Int,Int},Tuple{Int,Int}},Vector{Tuple{ComplexF64,TT}}}()
        for s1 in STATES, s2 in STATES
            e1 = _evolved_local(s1, cdag1, c1, n)
            e2 = _evolved_local(s2, cdag2, c2, n)
            table[(s1, s2)] = dmult(e1, e2)
        end
        return table
    elseif kind === :density
        n = 1
        cdag1, c1 = _density_atoms(theta, n)
        TT = getinttype(n)
        table = Dict{Tuple{Int,Int},Vector{Tuple{ComplexF64,TT}}}()
        for s1 in STATES
            table[s1] = _evolved_local(s1, cdag1, c1, n)
        end
        return table
    elseif kind === :nondiagonal
        n = 4
        slot_p, slot_q, slot_r, slot_s = perm
        atoms = _nondiag_atoms(theta, n, slot_p, slot_q, slot_r, slot_s)
        # atoms_by_slot[k] = (cdag, c) atom pair for whichever role sits at local slot k
        role_atoms = ((atoms.cdag_p, atoms.c_p), (atoms.cdag_q, atoms.c_q),
            (atoms.cdag_r, atoms.c_r), (atoms.cdag_s, atoms.c_s))
        slot_of_role = (slot_p, slot_q, slot_r, slot_s)
        atoms_by_slot = Vector{Tuple{Any,Any}}(undef, 4)
        for role in 1:4
            atoms_by_slot[slot_of_role[role]] = role_atoms[role]
        end

        TT = getinttype(n)
        table = Dict{NTuple{4,Tuple{Int,Int}},Vector{Tuple{ComplexF64,TT}}}()
        for s1 in STATES, s2 in STATES, s3 in STATES, s4 in STATES
            e1 = _evolved_local(s1, atoms_by_slot[1]..., n)
            e2 = _evolved_local(s2, atoms_by_slot[2]..., n)
            e3 = _evolved_local(s3, atoms_by_slot[3]..., n)
            e4 = _evolved_local(s4, atoms_by_slot[4]..., n)
            table[(s1, s2, s3, s4)] = dmult(dmult(dmult(e1, e2), e3), e4)
        end
        return table
    elseif kind === :densityhopping
        n = 3
        slot_p, slot_i, slot_j = perm3
        atoms = _densityhopping_atoms(theta, n, slot_p, slot_i, slot_j)
        role_atoms = ((atoms.cdag_p, atoms.c_p), (atoms.cdag_i, atoms.c_i), (atoms.cdag_j, atoms.c_j))
        slot_of_role = (slot_p, slot_i, slot_j)
        atoms_by_slot = Vector{Tuple{Any,Any}}(undef, 3)
        for role in 1:3
            atoms_by_slot[slot_of_role[role]] = role_atoms[role]
        end

        TT = getinttype(n)
        table = Dict{NTuple{3,Tuple{Int,Int}},Vector{Tuple{ComplexF64,TT}}}()
        for s1 in STATES, s2 in STATES, s3 in STATES
            e1 = _evolved_local(s1, atoms_by_slot[1]..., n)
            e2 = _evolved_local(s2, atoms_by_slot[2]..., n)
            e3 = _evolved_local(s3, atoms_by_slot[3]..., n)
            table[(s1, s2, s3)] = dmult(dmult(e1, e2), e3)
        end
        return table
    else
        throw(ArgumentError("unknown gate kind $kind; expected :hopping, :density, :densitydensity, :nondiagonal, :densityhopping or :givens"))
    end
end

# ------------------------------------------------------------------ #
#               flattening a table into transfer-map columns           #
# ------------------------------------------------------------------ #

"The `build_lookup_table` key of the restricted local term `s` on `k` slots."
_tablekey(kind::Symbol, s::Integer, k::Int) =
    kind === :density ? localstate(s, 1) : ntuple(slot -> localstate(s, slot), k)

"""
    _transfer_columns(kind, theta, sites; perm, perm3) -> columns

Flatten `build_lookup_table`'s Dict into `DiracTransferMap` columns for a
gate placed on the actual `sites` (extraction order). Column `s` in
`0:4^k-1` is the image of the restricted local term `s`; each branch
`(c, w)` becomes `(embed(w, sites, ...), sigmask, c)`, where `sigmask`
folds the two `reorder_sign`s of the apply loop into one precomputed mask
(`s0*se = (-1)^⟨p_rest, S(p_in) ⊕ S(p_out)⟩` and `S = _suffix_parity` is
XOR-linear).
"""
function _transfer_columns(kind::Symbol, theta::Real, sites;
    perm::NTuple{4,Int}=(1, 2, 3, 4), perm3::NTuple{3,Int}=(1, 2, 3))
    k = length(sites)
    table = build_lookup_table(kind, theta; perm=perm, perm3=perm3)
    nf = maximum(sites)
    TT = getinttype(nf)
    AM = alternatingmask(TT)

    columns = Vector{Vector{Tuple{TT,TT,ComplexF64}}}(undef, 4^k)
    for s in 0:(4^k - 1)
        key = _tablekey(kind, s, k)
        w_emb = embed(s, sites, nf)
        columns[s+1] = _diagfirst!(_sigmask_column(table[key], sites, nf, TT, AM, w_emb), w_emb)
    end
    return columns
end

"""
Normalize a transfer-map column so its diagonal entry (output == input) comes
FIRST -- the vector-cache kernel relies on this to update only the original
slot's coefficient without rewriting its term. At generic angles every column
already contains its diagonal; if it was dropped upstream (exact-zero
cancellation at special angles), an explicit zero-coefficient diagonal is
prepended. The
prepended sigmask is `zero(TT)`: input == output means `_suffix_parity(0) = 0`.
"""
function _diagfirst!(column::Vector{Tuple{TT,TT,ComplexF64}}, w_emb::TT) where {TT}
    idx = findfirst(e -> e[1] == w_emb, column)
    if idx === nothing
        pushfirst!(column, (w_emb, zero(TT), ComplexF64(0)))
    elseif idx != 1
        column[1], column[idx] = column[idx], column[1]
    end
    return column
end

"""
Branches below this are floating-point residue, not structure. `_combine` sums
the BCH atoms in double precision and only drops coefficients that cancel to
EXACTLY zero, so a branch that ought to vanish identically survives at O(1e-17)
-- 246 of `:nondiagonal`'s 886 entries, 30 of `:densityhopping`'s 196, and 2 to
6 of `:hopping`'s depending on the angle. Every one of them is written by the
apply, sorted by the merge, and only then killed by `min_abs_coeff`.

Dropping them here is what makes the entry counts a property of the GATE rather
than of the angle (36 / 20 / 166 / 640 for hopping / densitydensity /
densityhopping / nondiagonal, at any theta -- pinned in FermionicPropagation's test_lookup_tables.jl),
and it is what leaves `:hopping` with the four branch masks its Klein-group
structure predicts instead of six.

ponytail: one absolute cutoff for every kind. The coefficients are bounded by 1
(they are products of sines, cosines and e^{iθ}-1), so an absolute test is a
relative one here; revisit if a gate ever carries an unnormalized prefactor.
"""
const _TABLE_ATOL = 1e-12

"""
Fold one table entry's branches into a transfer-map column, dropping the
`_TABLE_ATOL` residue. A dropped
diagonal is restored by `_diagfirst!`, so the columns keep their invariant.
"""
function _sigmask_column(branches, sites, nf, ::Type{TT}, AM, xlocal_full) where {TT}
    p_in = xor(xlocal_full, xlocal_full >> 1) & AM
    column = Tuple{TT,TT,ComplexF64}[]
    sizehint!(column, length(branches))
    for (c, w) in branches
        abs(c) < _TABLE_ATOL && continue
        wfull = embed(w, sites, nf)
        p_out = xor(wfull, wfull >> 1) & AM
        push!(column, (wfull, _suffix_parity(xor(p_in, p_out)), ComplexF64(c)))
    end
    return column
end
