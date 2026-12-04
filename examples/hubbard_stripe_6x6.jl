# Doublon-stripe quench on a periodic 6x6 Fermi-Hubbard lattice: two adjacent doubly occupied
# sites at t = 0, evolved with 2nd-order (Strang) Trotter steps of
#     H = -J Σ_<ij>,σ (f†_iσ f_jσ + h.c.) + U Σ_i n_i↑ n_i↓,
# measuring the total double occupancy <N_d>(t) = Σ_i <n_i↑ n_i↓>(t) by backpropagating the
# observable N_d through the circuit (Heisenberg picture) and reading it off the Fock state.
#
# Run from the repository root:  julia --project -t 8 examples/hubbard_stripe_6x6.jl [nsteps]
using DiracPropagation
using PauliPropagation: rectanglebricktopology
using Printf

const Lx, Ly = 6, 6
const J, U = 1.0, 4.0
const dt = 0.1
const nsteps = parse(Int, get(ARGS, 1, "10"))
const min_abs_coeff = 1e-3                 # coefficient truncation: the one approximation made
const stripe = [(0, 0), (1, 0)]            # doubly occupied sites (x, y), 0-based

nsites = Lx * Ly
site(x, y) = 1 + mod(x, Lx) + Lx * mod(y, Ly)
up(i) = mode_index(i, :up; spinful=true)   # mode 2i-1
dn(i) = mode_index(i, :down; spinful=true) # mode 2i

# one Strang step: hopping at -J dt/2 on the four brick layers, U dt on every site, then the
# same hopping gates in reverse order (the gate objects are shared, their tables build once)
topo = rectanglebricktopology(Lx, Ly; periodic_x=true, periodic_y=true)
step = hubbard_chain(nsites, topo, J / 2, U, dt; spin_weight=true)
circuit = [step; reverse(step[1:2length(topo)])]

# the observable N_d = Σ_i n_i↑ n_i↓, zoned for multithreading (one zone per thread)
Nd = DiracSum(ComplexF64, nsites, true)
for i in 1:nsites
    add!(Nd, sitemask(getinttype(2nsites), (up(i), dn(i))), 1.0 + 0im)
end
obs = MultiDiracSum(VectorDiracSum(Nd), defaultnzones())

# the initial Fock state and the per-spin weight caps: a string with more f's of one spin
# than that spin has particles has zero overlap with the state at all later times, so the
# caps drop nothing that could still contribute (exact, unlike min_abs_coeff)
occupied = [m for (x, y) in stripe for m in (up(site(x, y)), dn(site(x, y)))]
N = length(stripe)
caps = (max_weight_up=N, max_weight_dn=N, up_mask=spin_mask(nsites, :up), dn_mask=spin_mask(nsites, :down))

println("$(Lx)x$(Ly) torus, J=$J U=$U dt=$dt, stripe=$stripe, min_abs_coeff=$min_abs_coeff, ",
        "$(length(circuit)) gates/step, $(Threads.nthreads()) threads")
@printf("%6s  %12s  %10s  %8s\n", "t", "<N_d>", "strings", "time/s")
@printf("%6.2f  %12.8f  %10d  %8s\n", 0.0, fock_expectation(obs, occupied), length(obs), "-")
for n in 1:nsteps
    el = @elapsed propagate!(circuit, obs; min_abs_coeff, caps...)
    @printf("%6.2f  %12.8f  %10d  %8.2f\n", n * dt, fock_expectation(obs, occupied), length(obs), el)
end
