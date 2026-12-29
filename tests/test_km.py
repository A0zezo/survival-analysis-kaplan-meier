import pytest

from survival import kaplan_meier, log_rank_test, median_survival


def test_curve_by_hand():
    curve = kaplan_meier([1, 2, 3, 4], [1, 1, 0, 1])
    assert [step["time"] for step in curve] == [1, 2, 3, 4]
    assert curve[0]["survival"] == pytest.approx(0.75)     # 4 at risk, 1 event
    assert curve[1]["survival"] == pytest.approx(0.5)      # 3 at risk, 1 event
    assert curve[2]["survival"] == pytest.approx(0.5)      # censored, no change
    assert curve[3]["survival"] == pytest.approx(0.0)      # 1 at risk, 1 event
    assert [step["at_risk"] for step in curve] == [4, 3, 2, 1]


def test_median_survival():
    assert median_survival(kaplan_meier([1, 2, 3, 4], [1, 1, 0, 1])) == 2
    assert median_survival(kaplan_meier([1, 2, 3], [1, 0, 0])) is None


def test_censoring_only_shortens_the_risk_set():
    without = kaplan_meier([5, 6, 7, 8], [1, 1, 1, 1])
    with_censor = kaplan_meier([5, 6, 7, 8], [1, 1, 1, 0])
    assert without[-1]["survival"] == pytest.approx(0.0)
    assert with_censor[-1]["survival"] == pytest.approx(0.25)


def test_log_rank_on_identical_groups():
    statistic, p_value = log_rank_test([1, 2, 3, 4], [1, 1, 1, 1], [1, 2, 3, 4], [1, 1, 1, 1])
    assert statistic == pytest.approx(0.0)
    assert p_value == pytest.approx(1.0)


def test_log_rank_separates_very_different_groups():
    early = ([1, 2, 2, 3, 3], [1, 1, 1, 1, 1])
    late = ([10, 11, 12, 13, 14], [1, 1, 1, 1, 1])
    statistic, p_value = log_rank_test(*early, *late)
    assert statistic > 5
    assert p_value < 0.05


def test_validation():
    with pytest.raises(ValueError):
        kaplan_meier([], [])
    with pytest.raises(ValueError):
        kaplan_meier([1, 2], [1])
    with pytest.raises(ValueError):
        kaplan_meier([-1], [1])
    with pytest.raises(ValueError):
        kaplan_meier([1], [2])
    with pytest.raises(ValueError):
        log_rank_test([], [], [1], [1])
