module DiracPropagation

using PauliPropagation
export getinttype, terms, coefficients, termtype, coefftype, getcoeff, add!, set!, mult!, nsites, storage
using PauliPropagation.PropagationBase
export propagate, propagate!, truncate!, PropagationCache, mainsum, auxsum, swapsums!, copyswapsums!, extractsum!
import PauliPropagation: alternatingmask
using AcceleratedKernels
const AK = AcceleratedKernels

include("DiracDataTypes.jl")
export
    DiracString,
    DiracSum,
    AbstractDiracSum,
    alternatingmask,
    sitemask,
    localstate,
    nfermions,
    is_spinful,
    diracweight,
    embed,
    creation,
    annihilation,
    numberop,
    isdiagonal,
    dstate

include("DiracAlgebra.jl")
export
    reorder_sign,
    dmult

include("VectorDiracSum.jl")
export
    VectorDiracSum

include("PropagationCache.jl")
export
    AbstractDiracPropagationCache,
    VectorDiracPropagationCache

include("MultiDiracSum.jl")
export
    MultiDiracSum,
    MultiDiracPropagationCache,
    zones,
    nzones,
    zonesizes,
    zoneof,
    defaultnzones,
    withworkers

include("truncations.jl")
export
    truncate!

include("Propagation.jl")
export
    fock_expectation

include("sorting.jl")

include("GateLookup/DataTypes.jl")
export
    DiracTransferMap

include("GateLookup/create_table.jl")
export
    build_lookup_table,
    STATES

include("GateLookup/gates.jl")
export
    FGateLookup

include("GateLookup/lookuptailmerge.jl")

include("SpinfulFermions.jl")
export
    nmodes,
    mode_index,
    spin_mask,
    spin_hopping,
    spin_densitydensity,
    hubbard_U,
    hubbard_chain

end # module
