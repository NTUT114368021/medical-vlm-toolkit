import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from medical_vlm_toolkit.training import answer_only_loss


@unittest.skipIf(torch is None, "Install the training extra to test gradients")
class TestLoss(unittest.TestCase):
    def test_causal_shift_padding_and_backward(self):
        torch.manual_seed(11)
        head = torch.nn.Linear(4, 7)
        x = torch.randn(2, 5, 4, requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 3, 2], [-100, 1, 4, 3, 5]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        expected_targets = labels[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
        expected = torch.nn.functional.cross_entropy(
            head(x[:, :-1]).reshape(-1, 7), expected_targets.reshape(-1)
        )
        actual = answer_only_loss(head, x, labels, mask, chunk_size=2)
        torch.testing.assert_close(actual, expected)
        params = (x, head.weight, head.bias)
        torch.testing.assert_close(torch.autograd.grad(actual, params),
                                   torch.autograd.grad(expected, params))

    def test_missing_supervision(self):
        head = torch.nn.Linear(2, 3)
        x = torch.ones(1, 3, 2)
        with self.assertRaises(ValueError):
            answer_only_loss(head, x, torch.full((1, 3), -100))
