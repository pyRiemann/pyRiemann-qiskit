import numpy as np
from sklearn.preprocessing import RobustScaler

from pyriemann_qiskit.utils.preprocessing import NdRobustScaler


def test_ndrobustscaler(get_covmats):
    n_matrices, n_features = 5, 3

    X = get_covmats(n_matrices, n_features)

    scaler = NdRobustScaler()
    transformed_X = scaler.fit_transform(X)

    assert transformed_X.shape == X.shape

    # Check that each feature is scaled using RobustScaler
    for i in range(n_features):
        feature_before_scaling = X[:, i, :]
        feature_after_scaling = transformed_X[:, i, :]

        # Use RobustScaler to manually scale the feature and compare
        manual_scaler = RobustScaler()
        manual_scaler.fit(feature_before_scaling)
        manual_scaled_feature = manual_scaler.transform(feature_before_scaling)

        np.testing.assert_allclose(
            feature_after_scaling, manual_scaled_feature, rtol=1e-5
        )


def test_ndrobustscaler_does_not_modify_input(get_covmats):
    X = get_covmats(5, 3)
    X_before = X.copy()

    NdRobustScaler().fit_transform(X)

    np.testing.assert_array_equal(X, X_before)


def test_ndrobustscaler_integer_input():
    X = np.arange(5 * 3 * 4).reshape(5, 3, 4) ** 2

    # Compute the reference on a copy, before X is used.
    expected_X = NdRobustScaler().fit_transform(X.astype(float))

    np.testing.assert_allclose(NdRobustScaler().fit_transform(X), expected_X)
