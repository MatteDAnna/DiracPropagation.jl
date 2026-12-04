"""
    fock_expectation(state, occupied_modes) -> Float64

Expectation value ⟨n|O|n⟩ of the operator `state` on the Fock basis state
`|n⟩` with the given occupied modes (an iterable of 1-based mode indices).

Unlike Majorana strings (whose Fock-state overlap needs an `i^{...}`
phase-tracking argument, see `MajoranaPropagation.overlapwithfock`),
canonical Dirac strings need no phase bookkeeping here: a term is diagonal
(`a == b`, i.e. every site is `I` or `n_k` -- a lone `f_k`/`f_k†` always
annihilates a diagonal expectation) or it contributes exactly zero; a
diagonal term contributes its coefficient iff every `n_k` site it touches
is occupied in `|n⟩`.
"""
function fock_expectation(state::AbstractDiracSum, occupied_modes)
    total = zero(ComplexF64)
    occmask = sitemask(termtype(state), occupied_modes)
    for (x, c) in state
        isdiagonal(x) || continue
        (x & ~occmask) == 0 || continue
        total += c
    end
    return real(total)
end

# The gate type, its application and the Heisenberg `propagate!` wrapper
# (chronological in, reversed internally) live in GateLookup/gates.jl.
