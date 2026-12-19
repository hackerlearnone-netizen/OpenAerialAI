"""Written but unexecuted tests for the fixed paired statistic and proposal."""
import pytest
from openaerialai import environment_confirmatory as cfg

def test_fixed_scope():
    assert cfg.SAMPLE_COUNT == 900
    assert cfg.proposal()["new_training"] is False
    assert cfg.proposal()["geographic_independence"] is False

def test_exact_paired_statistic():
    assert cfg.exact_paired_pvalue(0, 0) == 1.0
    assert cfg.exact_paired_pvalue(4, 0) == 0.125
    assert cfg.exact_paired_pvalue(3, 3) == 1.0
    assert cfg.exact_paired_pvalue(1, 4) == cfg.exact_paired_pvalue(4, 1)

@pytest.mark.parametrize("a,b", [(-1,0),(0,901),(True,2),(1.5,2)])
def test_reject_invalid_counts(a,b):
    with pytest.raises(ValueError):
        cfg.exact_paired_pvalue(a,b)
