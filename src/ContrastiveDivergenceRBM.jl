module ContrastiveDivergenceRBM

using Random: randperm
using Optimisers: AbstractRule, setup, update!, Adam
using RestrictedBoltzmannMachines: RBM, moments_from_samples, sample_from_inputs,
    zerosum!, rescale_weights!, sample_v_from_v,
    ∂free_energy, ∂regularize!, CompositeRegularizer, L2FieldsRegularizer,
    L1WeightsRegularizer, L2WeightsRegularizer, L2L1WeightsRegularizer

include("minibatches.jl")
include("cd.jl")

end # module
