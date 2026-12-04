using DiracPropagation
using Test, LinearAlgebra, Random

include("oracle.jl")

@testset "DiracPropagation.jl" begin
    # every gate kind against dense conjugation, on both backends. The contiguous
    # :nondiagonal/:densityhopping gates (more branches than _MAX_BRANCH_BLOCKS) take
    # the vector backend's A-run sort, the scattered ones the XOR-branch sort.
    @testset "gate kinds vs dense, $backend" for backend in (:vector, :multi)
        N = 6
        spec = [(:hopping, (1, 4), 0.3), (:density, (3,), -0.7), (:densitydensity, (2, 5), 1.1),
            (:givens, (5, 2), 0.45), (:nondiagonal, (2, 1, 4, 3), 0.4), (:densityhopping, (4, 6, 5), -0.25),
            (:nondiagonal, (6, 1, 3, 5), 0.35), (:densityhopping, (2, 6, 1), 0.2), (:hopping, (3, 6), -0.5)]
        circuit = [FGateLookup(k, s, θ) for (k, s, θ) in spec]
        # `sites` of a role-carrying gate are sorted, so the dense side keeps the given roles
        gates = [(kind=k, sites=s, theta=θ) for (k, s, θ) in spec]

        Random.seed!(1)
        ds = DiracSum(ComplexF64, N)
        for _ in 1:300
            add!(ds, getinttype(N)(rand(0:4^N-1)), ComplexF64(randn(), randn()))
        end
        O = VectorDiracSum(ds)
        backend === :multi && (O = MultiDiracSum(O, 4))
        Mref = evolve(N, gates, dense(N, ds))
        propagate!(circuit, O; min_abs_coeff=0.0)
        @test length(O) > length(ds)
        @test isapprox(dense(N, O), Mref; atol=1e-9)
    end

    # the example's setup on a 4-site Hubbard ring (8 modes): Strang steps, total doublon
    # count, exact per-spin caps, read off a doublon pair with fock_expectation
    @testset "Hubbard ring doublons, $backend" for backend in (:vector, :multi)
        L, J, U, dt, nsteps = 4, 1.0, 3.0, 0.2, 3
        N = 2L
        topo = [(1, 2), (2, 3), (3, 4), (4, 1)]
        step = hubbard_chain(L, topo, J / 2, U, dt; spin_weight=true)
        circuit = [step; reverse(step[1:2length(topo)])]

        ds = DiracSum(ComplexF64, L, true)
        for i in 1:L
            add!(ds, sitemask(getinttype(N), (mode_index(i, :up; spinful=true), mode_index(i, :down; spinful=true))), 1.0 + 0im)
        end
        O = VectorDiracSum(ds)
        backend === :multi && (O = MultiDiracSum(O, 4))
        occupied = 1:4   # doublons on sites 1 and 2
        caps = (max_weight_up=2, max_weight_dn=2, up_mask=spin_mask(L, :up), dn_mask=spin_mask(L, :down))

        M = dense(N, ds)
        @test fock_expectation(O, occupied) ≈ 2
        for _ in 1:nsteps
            propagate!(circuit, O; min_abs_coeff=0.0, caps...)
            M = evolve(N, [(kind=g.kind, sites=g.sites, theta=g.theta) for g in circuit], M)
            @test fock_expectation(O, occupied) ≈ real(M[0b1111+1, 0b1111+1]) atol = 1e-10
        end
    end
end
