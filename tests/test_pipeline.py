import numpy as np

from dune_svr import DuneSVR


def test_fit_predict_inverse_scales() -> None:
    cross_set = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    dune_height = 2.9 * cross_set

    model = DuneSVR(test_size=0.25, random_state=7).fit(
        cross_set,
        dune_height,
    )
    predictions = model.predict(np.array([12.0, 32.0]))

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
    assert np.mean(predictions) > 0


def test_fit_and_evaluate_requires_enough_data() -> None:
    model = DuneSVR()

    try:
        model.fit_and_evaluate(
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([2.0, 4.0, 6.0, 8.0]),
        )
    except ValueError as error:
        assert "At least five observations" in str(error)
    else:
        raise AssertionError("Expected fewer-than-five-observation validation")
