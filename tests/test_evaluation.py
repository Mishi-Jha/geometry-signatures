import numpy as np
import pandas as pd

from geomsig.evaluation import evaluate_letter_logits, layerwise_accuracy, summarize


def test_evaluate_letter_logits_basic():
    logits = np.array([[5.0, 0, 0, 0], [0, 0, 0, 0], [0, 1.0, 3.0, 0]])
    ans = np.array([0, 3, 1])
    df = evaluate_letter_logits(logits, ans)
    assert df["correct"].tolist() == [True, False, False]
    assert df["pred_letter"].tolist() == ["A", "A", "C"]  # ties -> first index
    np.testing.assert_allclose(df["confidence"][1], 0.25)
    np.testing.assert_allclose(df["entropy"][1], np.log(4))
    np.testing.assert_allclose(df["margin"][1], 0.0, atol=1e-12)
    assert df["p_true"][2] < df["confidence"][2]


def test_layerwise_accuracy_shape_and_values():
    ll = np.zeros((2, 3, 4))
    ll[0, :, 1] = 1  # sample 0 predicts B at all layers
    ll[1, 2, 2] = 1  # sample 1 predicts C at last layer only (A elsewhere via ties)
    acc = layerwise_accuracy(ll, np.array([1, 2]))
    np.testing.assert_allclose(acc, [0.5, 0.5, 1.0])


def test_summarize_perfectly_calibrated_has_small_ece():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.25, 1.0, 20000)
    df = pd.DataFrame({"confidence": conf, "correct": rng.uniform(size=conf.size) < conf,
                       "pred_letter": "A"})
    s = summarize(df)
    assert s["ece"] < 0.02
