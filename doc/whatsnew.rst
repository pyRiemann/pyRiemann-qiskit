.. _whatsnew:

.. currentmodule:: pyriemann-qiskit

What's new in the package
=========================

v0.7.0 (dev)
------------

- Fix ``QuanticClassifierBase.predict_proba`` for nested classifiers without
  ``predict_proba``: probabilities are normalized per sample, and predictions
  are matched with class indices instead of labels.
- Quantum classifier wrappers support labels of any type, such as strings.
  ``score`` raises a ``ValueError`` for labels not seen during ``fit``.
- ``QuanticNCH.predict`` returns the original labels. Before, it returned class
  indices, so results change for labels other than 0, ..., n_classes - 1.
- ``predict`` is implemented in ``QuanticClassifierBase`` instead of in each
  quantum classifier wrapper.
- ``QuanticSVM.predict`` uses the decision function of QSVC instead of its
  probability estimates, which are unreliable with few training samples.
- ``QuanticSVM.predict_proba`` applies a softmax to the decision function, so that
  it is consistent with ``predict``. Probabilities change and are not calibrated:
  use ``sklearn.calibration.CalibratedClassifierCV`` if this is needed. This also
  fixes the probabilities of ``QuanticSVM(pegasos=True)``, which were inverted,
  and removes the use of the ``probability`` parameter of ``SVC``, deprecated in
  scikit-learn 1.9.
- Fix ``NearestConvexHull.fit``, which returned ``None`` instead of the instance.
  ``fit_transform`` and chained calls such as ``fit(X, y).predict(X)`` raised an error.
- Fix ``AndersonAccelerationOptimizer`` with non-periodic bounds, such as the
  ``[0, pi]`` bounds of QIOCE: parameter changes larger than 0.5 were altered as
  if the parameter had a period of 1, which could slow down or prevent convergence.
- Fix ``QuantumStateDiscriminator.fit``: each trial is normalized to unit trace
  before averaging, so every trial has the same weight in its class state
  whatever its power. Before, the covariances were averaged and normalized
  afterwards.
- Add ``SelfAlignAdapter`` in ``pyriemann_qiskit.utils.transfer``: each subject
  is re-centered and re-scaled on its own trials, without labels, and the
  prediction batch is aligned the same way. ``TLCrossSubjectEvaluation`` now
  records the prediction time (``score_time``) separately from the fit time.
- Resting-state examples: seeded runs, a Rodrigues2017 epoch window inside the
  10-s blocks (2-8 s), and new pipelines (QSD+TL, plain MDM, quantum-kernel
  baseline).

- Remove obsolete ``_training_input`` attribute and ``_split_classes`` helper
  from ``QuanticClassifierBase``, simplifying ``fit()`` to read feature dimensions directly.
- Correct integer convex-hull weights to enforce the simplex at the integer
  resolution and optimize using normalized weights. QAOA-CV hull estimates
  are projected onto the simplex. QAOA-CV exposes its decoded
  pre-projection solution for feasibility measurements.
- Add opt-in deterministic multi-start support to ``NaiveQAOAOptimizer`` via
  ``num_starts`` and ``seed``. The default remains one start.
- Add opt-in ``resolution_bounds`` evaluation to the convex-hull distance
  functions for integer encoded optimizers. The configured bound must be in
  the sequence, and the returned weights come from the resolution with the
  smallest original Log-Euclidean distance.
- Add an opt-in ``SingleExcitationHullOptimizer`` for continuous
  Log-Euclidean convex hulls. Exact probabilities are computed analytically
  from circuit angles. In shot mode, returned weights are conditional on
  valid one-excitation samples; the valid fraction is reported.

- Introduce a new category of optimization relying on probabilistic bit, aka p-bit.
  With this change, ``pyQiskitOptimizer`` was refactored to accept an encoding policy.

- Add ``RiemannianAdamOptimizer`` in ``pyriemann_qiskit.optimization.riemannian_adam``:
  Adam optimizer with manifold-aware retraction (periodic wrap / bound clipping) for
  variational quantum circuit parameters, complementing ``AndersonAccelerationOptimizer``.

- Replace the archived ``qiskit-optimization`` dependency with the actively maintained
  ``qiskit-addon-opt-mapper`` for problem modeling and conversion (``OptimizationProblem``,
  ``IntegerToBinary``, ``EqualityToPenalty``, ``from_docplex_mp``). ``NaiveQAOAOptimizer``'s
  use of ``MinimumEigenOptimizer`` is replaced by directly decoding the ``best_measurement``
  bitstring of ``QAOA.compute_minimum_eigenvalue``.

- Add ``CobylaOptimizer`` in the new ``pyriemann_qiskit.optimization.cobyla_optimizer``
  module: a ``qiskit_algorithms.optimizers.Optimizer`` wrapping
  ``scipy.optimize.minimize`` (method="COBYLA") that also enforces variable bounds
  (translated internally into inequality constraints, since COBYLA has no native
  `bounds` support), replacing ``qiskit_optimization.algorithms.CobylaOptimizer``.
  ``ClassicalOptimizer`` and ``QuanticMDM``/``QuanticNCH``'s ``classical_optimizer``
  parameter now take a ``qiskit_algorithms.optimizers.SciPyOptimizer`` instance (e.g.
  ``CobylaOptimizer()``, ``SLSQP()``) instead of a
  ``qiskit_optimization.algorithms.OptimizationAlgorithm``. Support for ``ADMMOptimizer``
  in ``qmean_logeuclid`` has been dropped, as it had no equivalent in the new dependency;
  ``ClassicalOptimizer()`` (COBYLA-based) is now the sole default.

v0.6.0
----------------

- Move ``docplex``, ``distance``, ``mean``, and ``anderson_optimizer`` modules
  from ``pyriemann_qiskit.utils`` to the new ``pyriemann_qiskit.optimization``
  subpackage. All imports must be updated accordingly (e.g.
  ``from pyriemann_qiskit.optimization.docplex import ClassicalOptimizer``).

- Migrate to Qiskit 2.x (qiskit==2.4.1) — major breaking changes resolved:

  - ``BackendSampler`` removed; replaced with ``BackendSamplerV2`` (keyword-only ``backend`` argument, ``default_shots`` option)
  - ``RawFeatureVector`` class removed; replaced with ``raw_feature_vector()`` function
  - ``ProviderV1`` removed from ``qiskit.providers``
  - Circuits must be pre-transpiled (ISA) before passing to ``BackendSamplerV2``; ``generate_preset_pass_manager`` added in ``docplex.py`` and ``wrappers.py``
  - ``VQC`` now receives a ``pass_manager`` to handle ``SamplerQNN`` transpilation
  - Sampler V2 ``run()`` API: ``run([(circuit, params)])`` replaces ``run(circuit, params)``; results use ``BitArray`` instead of ``quasi_dists``

- Bump qiskit-machine-learning to 0.9.0, qiskit-algorithms to 0.4.0, qiskit-ibm-runtime to 0.46.1, qiskit-aer to 0.17.2, qiskit-symb to 0.6.0
- Fix ``SymbFidelityStatevectorKernel`` cache key collision: ``num_qubits`` is now included in the cache filename
- Add ``regenerate_symb_cache.py`` utility script to rebuild the symb_statevectors cache

v0.5.0
------

- Improve sphinx documentation and readme
- Improve automation with pytest/tesmon
- Bump qiskit-machine-learning, qiskit-optimization
- Bump mne, mne-bids, sklearn, moabb and pyriemann
- Add QIOCE algorithm, Anderson optimization and Quantum state discriminator for EEG

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.5.0

v0.4.2
------

- Deprecate FirebaseConnector
- Remove deprecated function cov_to_corr_matrix
- Drop support for Python 3.9 and add support for Python 3.12
- QuanticMDM: Separate wrapper from algorithm
- Remove global optimizer: this change is transparent for MDM and NCH
- Bump mne, cvxpy, docplex and qiskit-aer to latest version

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.4.2

v0.4.1
------

- Bump qiskit-algorithm, imbalanced-learn, cvxpy, qiskit-ibm-runtime, moabb
- Add random seed generator to NCH
- Fix log product formula for NCH
- Add ablation studies for NCH
- Add "full" strategy to NCH
- Expose QAOA initial points
- Break the classification module into algorithms and wrappers
- Fix incorrect number of channels and selection condition inside ChannelSelection

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.4.1

v0.4.0
------

- Bump mne and numpy, qiskit-ibm-runtime, cvxpy and docplex, qiskit-aer, scikit-learn and imbalanced-learn
- Add implementation and support for QAOA-CV
- Improve doc rendering
- Separate import from docplex and quantum_provider
- Integrate with qiskit-symb

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.4.0

v0.3.0
------

- Migrate to Qiskit 1.0
- Update to Moabb 1.1.0, scipy 1.13.1 and pyRiemann 0.6
- Plot training curve for VQC and QAOA
- Quantum Autoencoder:
   A transformer implemented as a quantum circuit.
   It can be used for quantum denoising for example.
   (experimental)
- Example with distance visualization:
   An example on how to visualize the distance between two classes using MDM and NCH estimator.
- Added a new benchmark over many datasets:
   It allows pipelines to be evaluated on a fixed number of datasets for P300 and Motor Imagery. It also provides statisitcal plots using standardized mean differences (SMD) from MOABB for performance comparison of pipelines (or algorithms).

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.3.0

v0.2.0
------

- Bump dependencies
- Correct implementation of logeuclid distance
- Refactor MDM implementation
- Change default parameters for QuantumMDM
- Introduce Nearest Convex Hull classifier (NCH)
- Change the default feature map for quantum SVC
- Improve documentation
- Add pyRiemann-qiskit to the Qiskit ecosystem
- Improve Ci with automated benchmarks
- Deprecate cov_to_corr_matrix
- Create preprocessing.py
- Add visualization method
- Add an example with BI Illiteracy
- Add an example with financial data
- Fix issue with real quantum computer
- Add Judge Classifier

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.2.0

v0.1.0
------

- Remove support for python 3.7
- Bump dependencies
- Move QuantumClassifierWithDefaultRiemanianPipeline to the pipelines module
- Example using Quantum MDM on real data
- Example with quantum SVM on the titanic dataset
- Example with Motor Imagery
- Multiclass classification
- Add visualization module
- Example with quantum art visualization

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.1.0

v0.0.4
------

- Improve documentation, power point presentation, wiki and Readme
- Bump dependencies
- Fix firebase admin could not load because of google cloud
- Update docker image, and publish them on release
- Add support functions and example for MOABB with firebase connector
- Add a module to regroup quantum provider util functions
- Change quantum simulator to Aer - compatible with CUDA acceleration on Linux.
- Implement convex distance for Quantic MDM (Experimental)
- Improve workflow for Ci/Cd (cache results, automate linting)
- Add regularization of convex mean
- Fix examples not running on Ci/Cd

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.0.4

v0.0.3
------

- Enable python 3.10
- Bump cvxpy and qiskit-ibmq-provider
- Expose C and max_iter parameters for QSVC, SVC and Pegasos QSVC
- Add support for Firebase
- Improve Docker support
- Fix deprecated api method in sphinx
- Improve documentation:

  - display of sphinx documentation
  - Readme
  - `Wiki <https://github.com/pyRiemann/pyRiemann-qiskit/wiki>`_
  - Draft paper of the software

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.0.3

v0.0.2
------

- Migrate from qiskit-aqua to qiskit-ml
- Better support for docplex convex optimization model
- Add support for docker, making possible to use a containerized environment with this project
- Support for Pegasos implementation of quantum support-vector machines

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.0.2-dev

v0.0.1
------

- Repository base architecture
- Qiskit wrapper
- Example with toys dataset and ERP
- Exposure of hyperparameters (Shots, feature map, gamma, optimizer and variational form)
- Support for pytest class and parametrization
- Naive dimension reduction technics
- Default pipeline with Riemann geometry and Qiskit
- Support for docplex model for convex optimization
- Example with scikit-learn GridSearchCV
- Example with MOABB

Details:

https://github.com/pyRiemann/pyRiemann-qiskit/releases/tag/v0.0.1-dev
