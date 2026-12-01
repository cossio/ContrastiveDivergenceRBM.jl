# Changelog

All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- Require RestrictedBoltzmannMachines v8 (dropped compatibility with earlier versions).
  - Minibatches are now generated internally, since v8 removed `infinite_minibatches`
    (same behavior: a fresh permutation per epoch if `shuffle = true`, incomplete last batches dropped).
  - Regularization uses the regularizer objects of v8 (`L2FieldsRegularizer`, etc.); the
    `cd!` keywords `l2_fields`, `l1_weights`, `l2_weights` and `l2l1_weights` are unchanged.

## v2.0.0

- `callback` now receives the gradient as an argument `∂`.
- No other (breaking) changes, but tagging major release to be safe.

## v1.0.0

- Contrastive divergence algorithm for training Restricted Boltzmann Machines.
- Compatiblity with with RestrictedBoltzmannMachines v3.