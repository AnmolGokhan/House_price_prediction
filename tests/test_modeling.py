from house_price_prediction.modeling import regression_metrics, regression_pipeline


def test_regression_pipeline_returns_finite_metrics():
    X = [[1], [2], [3], [4]]
    y = [2, 4, 6, 8]
    model = regression_pipeline()
    model.fit(X, y)
    predictions = model.predict(X)
    metrics = regression_metrics(y, predictions)
    assert all(value == value for value in metrics.values())
    assert metrics["rmse"] >= 0


def test_mape_is_safe_for_zero_target():
    metrics = regression_metrics([0, 10], [1, 10])
    assert metrics["mape_pct"] >= 0
