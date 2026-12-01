"""
    infinite_minibatches(data; batchsize, shuffle = true)

Infinite iterator over minibatches of `data` (observations along the last dimension).
Each epoch goes through a fresh random permutation of the observations if `shuffle`,
or in order otherwise. Incomplete last batches are dropped. Yields 1-tuples `(batch,)`.
"""
function infinite_minibatches(data::AbstractArray; batchsize::Int, shuffle::Bool = true)
    nobs = size(data, ndims(data))
    1 ≤ batchsize ≤ nobs || throw(ArgumentError("batchsize must be in 1:$nobs; got $batchsize"))
    nbatches = nobs ÷ batchsize
    epochs = Iterators.map(_ -> shuffle ? randperm(nobs) : collect(1:nobs), Iterators.countfrom())
    return Iterators.flatmap(epochs) do perm
        Iterators.map(1:nbatches) do b
            idx = perm[((b - 1) * batchsize + 1):(b * batchsize)]
            (copy(selectdim(data, ndims(data), idx)),)
        end
    end
end
