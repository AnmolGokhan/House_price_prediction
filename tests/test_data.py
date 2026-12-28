from house_price_prediction.data import clean_for_modelling, load_raw_data, validate_data


def test_raw_data_load_and_quality():
    data = load_raw_data()
    assert data.shape == (14620, 23)
    quality = validate_data(data)
    assert quality["duplicates"] == 0
    assert quality["missing_cells"] == 0


def test_duplicate_removal_is_deterministic():
    data = load_raw_data()
    cleaned = clean_for_modelling(data)
    assert len(cleaned) <= len(data)
    assert cleaned.duplicated().sum() == 0
