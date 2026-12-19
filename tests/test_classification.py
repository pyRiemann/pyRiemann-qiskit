import warnings

import numpy as np
import pytest
from conftest import BinaryFVT, MultiClassFVT
from pyriemann.classification import TangentSpace
from pyriemann.estimation import XdawnCovariances
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from pyriemann_qiskit.classification import (
    ContinuousQIOCEClassifier,
    NearestConvexHull,
    QuanticClassifierBase,
    QuanticMDM,
    QuanticNCH,
    QuanticSVM,
    QuanticVQC,
)
from pyriemann_qiskit.optimization.docplex import build_qaoa_ansatz
from pyriemann_qiskit.utils.dataset import get_mne_sample
from pyriemann_qiskit.utils.filtering import NaiveDimRed
from pyriemann_qiskit.utils.hyper_params_factory import (
    create_mixer_rotational_X_gates,
    gen_x_feature_map,
)


@pytest.mark.parametrize(
    "estimator",
    [
        make_pipeline(
            XdawnCovariances(nfilter=1),
            TangentSpace(),
            NaiveDimRed(),
            QuanticSVM(quantum=False),
        ),
        make_pipeline(XdawnCovariances(nfilter=1), QuanticMDM(quantum=False)),
    ],
)
def test_get_set_params(estimator):
    skf = StratifiedKFold(n_splits=2)
    X, y = get_mne_sample()
    scr = cross_val_score(
        estimator, X, y, cv=skf, scoring="roc_auc", error_score="raise"
    )
    assert scr.mean() > 0


def test_vqc_classical_should_return_value_error():
    with pytest.raises(ValueError):
        QuanticVQC(quantum=False)


def test_qsvm_init_quantum_wrong_token():
    with pytest.raises(Exception):
        q = QuanticSVM(quantum=True, q_account_token="INVALID")
        q._init_quantum()


@pytest.mark.parametrize("quantum", [False, True])
def test_qsvm_init(quantum):
    """Test init of quantum classifiers"""

    q = QuanticSVM(quantum=quantum)
    q._init_quantum()
    assert q.quantum == quantum
    assert hasattr(q, "_backend") == quantum

    # A provider is only assigned when running on a real quantum backend
    assert not hasattr(q, "_provider")


def test_nch_init_full():
    """Test init of NCH classifier with `full` subsampling"""

    q = QuanticNCH(subsampling="full").fit(X=np.array([[0], [1]]), y=np.array([0, 1]))
    clf = q._classifier

    assert type(clf).__name__ == "NearestConvexHull"

    # Check "full" subsampling takes all training samples.
    assert clf.n_samples_per_hull == -1

    # Check it calls the "min" strategy on prediction.
    def mocked_process_sample_min_hull(*args):
        raise ValueError("Min strategy called")

    clf._process_sample_min_hull = mocked_process_sample_min_hull

    with pytest.raises(ValueError):
        clf._predict_distances(X=[0])


class TestClassicalSVM(BinaryFVT):
    """Tests the classic SVM version of Quantic SVM"""

    def get_params(self):
        quantum_instance = QuanticSVM(quantum=False, verbose=False)
        return {
            "n_samples": 100,
            "n_features": 9,
            "quantum_instance": quantum_instance,
            "type": "bin",
        }

    def check(self):
        # Check that all classes are predicted
        assert len(self.prediction) == len(self.labels)
        # Check if the proba for each classes are returned
        assert self.predict_proba.shape[1] == len(np.unique(self.labels))


class TestQuanticSVM(TestClassicalSVM):
    """Tests the Quantum version of Quantic SVM.
    It is executed on a simulated quantum computer.
    This test can also be run on a real computer by providing a qAccountToken.
    To do so, you need to use your own token, by registering on:
    https://quantum-computing.ibm.com/
    Note that the "real quantum version" of this test may also take some time.
    """

    def get_params(self):
        # use_fidelity_state_vector_kernel=False
        # fix an issue on MacOs
        quantum_instance = QuanticSVM(
            quantum=True, verbose=False, use_fidelity_state_vector_kernel=False
        )
        return {
            "n_samples": 10,
            "n_features": 4,
            "quantum_instance": quantum_instance,
            "type": "bin",
        }


class TestQuanticSVM_MultiClass(MultiClassFVT):
    """Perform SVM on a simulated quantum computer
    (multi-label classification)"""

    def get_params(self):
        return TestQuanticSVM.get_params(self)

    def check(self):
        TestQuanticSVM.check(self)


class TestQuanticPegasosSVM(TestClassicalSVM):
    """Same as TestQuanticSVM, except it uses
    PegasosQSVC instead of QSVC implementation.
    """

    def get_params(self):
        quantum_instance = QuanticSVM(quantum=True, verbose=False, pegasos=True)
        return {
            "n_samples": 10,
            "n_features": 4,
            "quantum_instance": quantum_instance,
            "type": "bin",
        }


class TestQuanticVQC(BinaryFVT):
    """Perform VQC on a simulated quantum computer"""

    def get_params(self):
        quantum_instance = QuanticVQC(verbose=False)
        # To achieve testing in a reasonable amount of time,
        # you need to reduce the number of features and the number of samples
        return {
            "n_samples": 6,
            "n_features": 4,
            "quantum_instance": quantum_instance,
            "type": "rand",
        }

    def check(self):
        # Considering the inputs, this probably make no sense to test accuracy.
        # Instead, we could consider this test as a canary test
        assert len(self.prediction) == len(self.labels)
        # Check if the number of classes is consistent
        assert len(np.unique(self.prediction)) == len(np.unique(self.labels))
        # Check if the proba for each classes are returned
        assert self.predict_proba.shape[1] == len(np.unique(self.labels))


class TestQuanticVQC_MultiClass(MultiClassFVT):
    """Perform VQC on a simulated quantum computer
    (multi-label classification)"""

    def get_params(self):
        # multi-inheritance pattern
        return TestQuanticVQC.get_params(self)

    def check(self):
        TestQuanticVQC.check(self)


class TestClassicalMDM(BinaryFVT):
    """Test the classical version of MDM using the QuanticMDM wrapper."""

    def get_params(self):
        quantum_instance = QuanticMDM(
            quantum=False,
            verbose=False,
            metric={"mean": "logdet", "distance": "logdet"},
        )
        return {
            "n_samples": 50,
            "n_features": 9,
            "quantum_instance": quantum_instance,
            "type": "bin_cov",
        }

    def check(self):
        assert len(self.prediction) == len(self.labels)
        # Check if the number of classes is consistent
        assert len(np.unique(self.prediction)) == len(np.unique(self.labels))
        # Check if the proba for each classes are returned
        assert self.predict_proba.shape[1] == len(np.unique(self.labels))


class TestQuanticMDM_MultiClass(MultiClassFVT):
    """Perform MDM on a simulated quantum computer
    (multi-label classification)"""

    def get_params(self):
        return TestClassicalMDM.get_params(self)

    def check(self):
        TestClassicalMDM.check(self)


class TestNCHWrapper(BinaryFVT):
    """Test the classical version of NCH using the QuanticNCH wrapper."""

    def get_params(self):
        quantum_instance = QuanticNCH(
            n_hulls_per_class=1,
            n_samples_per_hull=3,
            subsampling="random",
            quantum=False,
        )
        return {
            "n_samples": 50,
            "n_features": 7,
            "quantum_instance": quantum_instance,
            "type": "bin_cov",
        }

    def check(self):
        assert len(self.prediction) == len(self.labels)
        # Check if the number of classes is consistent
        assert len(np.unique(self.prediction)) == len(np.unique(self.labels))
        # Check if the proba for each classes are returned
        assert self.predict_proba.shape[1] == len(np.unique(self.labels))


class TestNCHClassical(BinaryFVT):
    """Test the classical version of NearestConvexHull (without wrapper)"""

    def get_params(self):
        quantum_instances = [
            NearestConvexHull(
                n_hulls_per_class=1, n_samples_per_hull=3, subsampling="random"
            ),
            NearestConvexHull(n_samples_per_hull=3, subsampling="min"),
            NearestConvexHull(subsampling="full"),
        ]
        return [
            {
                "n_samples": 50,
                "n_features": 7,
                "quantum_instance": quantum_instance,
                "type": "bin_cov",
            }
            for quantum_instance in quantum_instances
        ]

    def check(self):
        assert len(self.prediction) == len(self.labels)
        # Check if the number of classes is consistent
        assert len(np.unique(self.prediction)) == len(np.unique(self.labels))
        # Check if the proba for each classes are returned
        assert self.predict_proba.shape[1] == len(np.unique(self.labels))


# ---------------------------------------------------------------------------
# Regression: qaoa_initial_points mutable list default not shared
# ---------------------------------------------------------------------------


def test_quantic_mdm_initial_points_not_shared():
    a, b = QuanticMDM(quantum=False), QuanticMDM(quantum=False)
    assert a.qaoa_initial_points is not b.qaoa_initial_points


def test_quantic_nch_initial_points_not_shared():
    a, b = QuanticNCH(quantum=False), QuanticNCH(quantum=False)
    assert a.qaoa_initial_points is not b.qaoa_initial_points


def test_quantic_mdm_mutating_initial_points_does_not_affect_other():
    a, b = QuanticMDM(quantum=False), QuanticMDM(quantum=False)
    a.qaoa_initial_points.append(99.0)
    assert 99.0 not in b.qaoa_initial_points


# ---------------------------------------------------------------------------
# Regression: NearestConvexHull.fit returns the instance
# ---------------------------------------------------------------------------


def test_nch_fit_returns_self(get_dataset):
    X, y = get_dataset(10, 3, 2, "bin_cov")
    nch = NearestConvexHull(n_jobs=1, n_samples_per_hull=3)
    assert nch.fit(X, y) is nch
    # fit_transform relies on it
    assert nch.fit_transform(X, y).shape == (10, 2)


# ---------------------------------------------------------------------------
# Regression: optimizer instances not shared between instances
# ---------------------------------------------------------------------------


def test_quantic_mdm_optimizers_not_shared():
    a, b = QuanticMDM(quantum=False), QuanticMDM(quantum=False)
    assert a.classical_optimizer is not b.classical_optimizer
    assert a.qaoa_optimizer is not b.qaoa_optimizer


def test_quantic_nch_optimizers_not_shared():
    a, b = QuanticNCH(quantum=False), QuanticNCH(quantum=False)
    assert a.classical_optimizer is not b.classical_optimizer
    assert a.qaoa_optimizer is not b.qaoa_optimizer


def test_nch_optimizer_not_shared():
    a, b = NearestConvexHull(), NearestConvexHull()
    assert a.optimizer is not b.optimizer


def test_continuous_qioce_optimizer_not_shared():
    a, b = ContinuousQIOCEClassifier(), ContinuousQIOCEClassifier()
    assert a.optimizer is not b.optimizer


# ---------------------------------------------------------------------------
# Regression: ContinuousQIOCEClassifier uses composition, not inheritance
# ---------------------------------------------------------------------------


def test_build_qaoa_ansatz_circuit_shape():
    mixer = create_mixer_rotational_X_gates(0)
    ansatz, input_params = build_qaoa_ansatz(mixer, n_reps=1, n_var=2)
    assert ansatz is not None
    assert len(input_params) == 2


def test_continuous_qioce_no_simulation_warning_on_init():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ContinuousQIOCEClassifier()
    messages = [str(w.message) for w in caught]
    assert not any("only supports simulation" in m for m in messages)


# ---------------------------------------------------------------------------
# Regression: class labels versus class indices (#479)
# ---------------------------------------------------------------------------


class _NoProbaClassifier(ClassifierMixin, BaseEstimator):
    """Classifier without predict_proba. The first feature is the class index."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return self.classes_[X[:, 0].astype(int)]


class _NoProbaWrapper(QuanticClassifierBase):
    def _init_algo(self, n_features):
        return _NoProbaClassifier()


LABELS = [[0, 1], [1, 2], [-1, 1], ["Target", "NonTarget"]]


def _separable_data(labels, n_samples=20):
    """Two well-separated classes, as vectors and as SPD matrices"""
    rs = np.random.RandomState(42)
    indices = np.arange(n_samples) % 2
    vectors = rs.normal(scale=0.1, size=(n_samples, 2)) + indices[:, np.newaxis]
    scales = 1 + 9 * indices + rs.uniform(size=n_samples)
    covmats = scales[:, np.newaxis, np.newaxis] * np.eye(2)
    return vectors, covmats, np.array(labels)[indices]


@pytest.mark.parametrize("labels", LABELS + [[0, 1, 2], ["a", "b", "c"]])
def test_predict_proba_fallback(labels):
    classes = np.unique(labels)
    indices = np.array([0, 0, *range(len(classes))])
    X, y = np.column_stack([indices, indices]).astype(float), classes[indices]
    clf = _NoProbaWrapper(quantum=False, verbose=False).fit(X, y)

    np.testing.assert_array_equal(clf.predict(X), y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(y), len(classes))
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(clf.classes_[proba.argmax(axis=1)], y)
    # Probabilities do not depend on the other samples
    np.testing.assert_allclose(clf.predict_proba(X[:1]), proba[:1])


@pytest.mark.parametrize("labels", LABELS)
@pytest.mark.parametrize(
    "clf, use_covmats",
    [
        (QuanticSVM(quantum=False, verbose=False), False),
        (QuanticMDM(quantum=False, verbose=False), True),
        (QuanticNCH(quantum=False, verbose=False, subsampling="full"), True),
    ],
)
def test_predict_returns_original_labels(clf, use_covmats, labels):
    vectors, covmats, y = _separable_data(labels)
    X = covmats if use_covmats else vectors
    clf.fit(X, y)
    np.testing.assert_array_equal(clf.predict(X), y)
    assert clf.score(X, y) == 1


def test_quantum_svm_predicts_string_labels():
    X, _, y = _separable_data(["Target", "NonTarget"])
    clf = QuanticSVM(quantum=True, verbose=False, seed=42, use_qiskit_symb=False)
    assert np.isin(clf.fit(X, y).predict(X), y).all()


def test_score_unknown_labels():
    X, _, y = _separable_data(["a", "c"])
    clf = QuanticSVM(quantum=False, verbose=False).fit(X, y)
    with pytest.raises(ValueError, match="not seen during fit"):
        clf.score(X, np.full(len(y), "b"))


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classical_svm_proba_matches_predict(n_classes):
    """With overlapping classes and few samples"""
    rs = np.random.RandomState(42)
    for n_samples in [12, 24, 60]:
        y = np.arange(n_samples) % n_classes
        X = rs.normal(size=(n_samples, 2)) + y[:, np.newaxis]
        clf = QuanticSVM(quantum=False, verbose=False).fit(X, y)
        X_test = rs.normal(scale=2, size=(200, 2)) + 1
        proba = clf.predict_proba(X_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1)
        np.testing.assert_array_equal(proba.argmax(axis=1), clf.predict(X_test))


@pytest.mark.parametrize("pegasos", [False, True])
def test_quantum_svm_proba_matches_predict(pegasos):
    X, _, y = _separable_data(["Target", "NonTarget"])
    clf = QuanticSVM(
        quantum=True,
        pegasos=pegasos,
        verbose=False,
        seed=42,
        use_qiskit_symb=False,
        gen_feature_map=gen_x_feature_map(),
    ).fit(X, y)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(clf.predict(X), y)
    np.testing.assert_array_equal(clf.classes_[proba.argmax(axis=1)], y)


def test_svm_with_calibration():
    X, _, y = _separable_data(["Target", "NonTarget"])
    clf = QuanticSVM(quantum=False, verbose=False)
    clf = CalibratedClassifierCV(clf, ensemble=False).fit(X, y)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1)
    np.testing.assert_array_equal(clf.predict(X), y)
