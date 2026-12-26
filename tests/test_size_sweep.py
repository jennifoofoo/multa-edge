import numpy as np
from sklearn.metrics import roc_auc_score

from fewshot_eval import defect_patches
from size_sweep import paired_difference, size_groups, summary, wins


def random_results(shift, seed=0):
    rng = np.random.default_rng(seed)
    scores = np.concatenate([rng.normal(0, 1, (3, 40)), rng.normal(shift, 1, (3, 50))], axis=1)
    return scores, (wins(scores, 40), rng.integers(0, 2, 50).astype(float))


def test_wins_equal_roc_auc():
    scores, (win, _) = random_results(1.0)
    y = np.arange(90) >= 40
    assert np.isclose(win.mean(), np.mean([roc_auc_score(y, s) for s in scores]))


def test_interval_contains_the_estimate():
    s = summary([random_results(1.0, i)[1] for i in range(3)])
    assert s["auc_ci95"][0] < s["auc"] < s["auc_ci95"][1]
    assert s["hit_rate_ci95"][0] < s["hit_rate"] < s["hit_rate_ci95"][1]


def test_paired_difference():
    weak, strong = ([random_results(shift, i)[1] for i in range(3)] for shift in (0.2, 2.0))
    assert paired_difference(strong, strong)["auc"] == {"difference": 0.0, "ci95": [0.0, 0.0]}
    assert paired_difference(strong, weak)["auc"]["ci95"][0] > 0


def test_size_groups():
    assert size_groups([0, 1, 2, 3, 4, 5, 6]).tolist() == [-1, 0, 0, 1, 1, 2, 2]


def test_defect_patches_are_widened_by_one():
    mask = np.zeros((448, 448), bool)
    assert defect_patches(mask) is None
    mask[14 * 5 + 3, 14 * 7 + 3] = True
    hit = defect_patches(mask).reshape(32, 32)
    assert hit.sum() == 9 and hit[4:7, 6:9].all()
