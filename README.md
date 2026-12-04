# DiracPropagation.jl
A minimal Julia library for Dirac-string propagation of fermionic quantum circuits and quantum systems.
It is a self-contained extract of the code used for large 2D Fermi-Hubbard simulations, kept to what a
doublon-stripe quench needs.

## Usage
DiracPropagation.jl builds on [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl) (0.9.2).
To install it, use the following commands in Julia's REPL:
```julia
using Pkg
Pkg.activate("path/to/project")
Pkg.add(url="https://github.com/MatteDAnna/DiracPropagation.jl")
```
or
```julia
Pkg.add(url="https://github.com/MatteDAnna/DiracPropagation.jl", rev="branch_name")
```
to install a specific branch `branch_name`. Afterward, include
```julia
using DiracPropagation
using PauliPropagation
```
in the script where you want to use it. To run the examples and tests of this repository directly:
```bash
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## Dirac Propagation
An observable is a sum of canonical Dirac strings: on every fermionic mode a string carries one of
`I`, `f†`, `f`, `n = f†f`, in fixed mode order. The observable is propagated in the Heisenberg picture,
`O → U† O U`, gate by gate. Each gate `exp(iθG)` touches only a few modes, so its action on any string is
read off a lookup table built once per gate: the local piece of the string on the gate's modes branches into
a handful of local strings, with a sign that depends only on the parity of the rest of the string.

Two truncations keep the number of strings in check:
- `min_abs_coeff` drops strings with small coefficients, the one approximation made;
- `max_weight_up` / `max_weight_dn` (with `spin_mask`) drop strings with more `f`'s of one spin than the
  initial state has particles of that spin. Those strings have zero overlap with the state at all later
  times, so this cutoff is exact.

The expectation value on a Fock state, `fock_expectation(O, occupied_modes)`, is the sum of the
coefficients of the diagonal strings (`I`/`n` only) whose `n`'s all sit on occupied modes.

Observables live in a `VectorDiracSum` (sorted arrays) or a `MultiDiracSum` (one `VectorDiracSum` per
thread, the default for multithreaded runs). Gates are `FGateLookup(kind, sites, θ)` with `kind` one of
`:hopping`, `:density`, `:densitydensity`, `:givens`, `:densityhopping`, `:nondiagonal`; `hubbard_chain`
builds one Trotter step of the Fermi-Hubbard model on any lattice topology.

## Quick start
`examples/hubbard_stripe_6x6.jl` quenches a stripe of two doublons on a periodic 6x6 Fermi-Hubbard lattice,
$$H=-J\sum_{\langle i,j\rangle,\sigma}\left(f^\dagger_{i\sigma}f_{j\sigma}+f^\dagger_{j\sigma}f_{i\sigma}\right)+U\sum_i n_{i\uparrow}n_{i\downarrow},$$
and tracks the total double occupancy $\langle N_d\rangle(\tau)=\sum_i\langle n_{i\uparrow}n_{i\downarrow}\rangle(\tau)$:
```julia
using DiracPropagation
using PauliPropagation: rectanglebricktopology

Lx, Ly, J, U, dt = 6, 6, 1.0, 4.0, 0.1
nsites = Lx * Ly
site(x, y) = 1 + mod(x, Lx) + Lx * mod(y, Ly)
up(i) = mode_index(i, :up; spinful=true)     # mode 2i-1
dn(i) = mode_index(i, :down; spinful=true)   # mode 2i

# one second-order (Strang) Trotter step
topo = rectanglebricktopology(Lx, Ly; periodic_x=true, periodic_y=true)
step = hubbard_chain(nsites, topo, J / 2, U, dt; spin_weight=true)
circuit = [step; reverse(step[1:2length(topo)])]

# the observable N_d, one zone per thread
Nd = DiracSum(ComplexF64, nsites, true)
for i in 1:nsites
    add!(Nd, sitemask(getinttype(2nsites), (up(i), dn(i))), 1.0 + 0im)
end
obs = MultiDiracSum(VectorDiracSum(Nd), defaultnzones())

# doublons on sites (0,0) and (1,0): two particles per spin
occupied = [up(site(0, 0)), dn(site(0, 0)), up(site(1, 0)), dn(site(1, 0))]
caps = (max_weight_up=2, max_weight_dn=2, up_mask=spin_mask(nsites, :up), dn_mask=spin_mask(nsites, :down))

for n in 1:10
    propagate!(circuit, obs; min_abs_coeff=1e-3, caps...)
    @show n * dt, fock_expectation(obs, occupied), length(obs)
end
```
Run it with
```bash
julia --project -t 8 examples/hubbard_stripe_6x6.jl 8
```
where the argument is the number of Trotter steps (default 10). With 8 threads on a laptop the first 8 steps
(τ = 0.8) take about 15 s and 2.5 GB, ending at 6.7·10⁶ strings and $\langle N_d\rangle(0.8) = 0.8393$.
The string count keeps growing up to τ ≈ 4 (about 5·10⁷ strings at `min_abs_coeff = 1e-3`), so longer
times call for more memory or a larger `min_abs_coeff`.
