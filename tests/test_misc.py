import torch

from src.utils.misc import calc_group_var


def test_calc_group_var_accepts_half_precision():
    values = torch.tensor(
        [[1.0], [3.0], [2.0], [6.0]],
        dtype=torch.float16,
    )
    index = torch.tensor([0, 0, 1, 1])

    variance = calc_group_var(values, index)

    assert variance.dtype == torch.float32
    torch.testing.assert_close(variance, torch.tensor([[1.0], [4.0]]))
