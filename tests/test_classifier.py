"""Tests for the style classifier."""

import pytest
import torch


class TestStyleClassifier:
    """Test classifier architecture and forward pass.

    Note: these tests use a tiny random model to avoid downloading
    the full DeBERTa weights in CI. Integration tests with real
    weights should be run separately.
    """

    @pytest.fixture
    def mock_classifier(self):
        """Create a classifier with random weights for testing."""
        from marcello.classifier.model import StyleClassifier

        model = StyleClassifier.__new__(StyleClassifier)
        torch.nn.Module.__init__(model)

        # tiny encoder mock
        hidden_size = 32
        model.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_size, 1),
        )
        return model, hidden_size

    def test_mean_pool(self, mock_classifier):
        model, hidden_size = mock_classifier

        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)
        attention_mask = torch.ones(batch_size, seq_len)
        # mask out last 3 tokens for first sample
        attention_mask[0, 7:] = 0

        pooled = model.mean_pool(hidden_states, attention_mask)

        assert pooled.shape == (batch_size, hidden_size)
        # first sample should only average over first 7 tokens
        expected_0 = hidden_states[0, :7].mean(dim=0)
        assert torch.allclose(pooled[0], expected_0, atol=1e-5)

    def test_classifier_output_shape(self, mock_classifier):
        model, hidden_size = mock_classifier
        pooled = torch.randn(4, hidden_size)
        logits = model.classifier(pooled).squeeze(-1)
        assert logits.shape == (4,)


class _TwoPartModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        self.classifier = torch.nn.Linear(4, 1)
        self.encoder[0].weight.requires_grad_(False)
        self.encoder[0].bias.requires_grad_(False)


def test_param_groups_give_trainable_encoder_layers_their_own_rate():
    from marcello.classifier.train import ClassifierTrainingConfig, _param_groups

    config = ClassifierTrainingConfig(learning_rate=1e-3, encoder_learning_rate=2e-5)
    head, encoder = _param_groups(_TwoPartModel(), config)
    assert head["lr"] == 1e-3 and len(head["params"]) == 2
    assert encoder["lr"] == 2e-5 and len(encoder["params"]) == 2


def test_param_groups_default_to_one_rate_and_skip_a_frozen_encoder():
    from marcello.classifier.train import ClassifierTrainingConfig, _param_groups

    model = _TwoPartModel()
    assert _param_groups(model, ClassifierTrainingConfig(learning_rate=1e-3))[1]["lr"] == 1e-3

    for param in model.encoder.parameters():
        param.requires_grad_(False)
    assert len(_param_groups(model, ClassifierTrainingConfig())) == 1


def test_get_device_honours_an_explicit_request():
    from marcello.classifier.train import _get_device

    assert _get_device("cpu") == torch.device("cpu")
    # no request keeps the automatic choice, which never picks MPS
    assert _get_device(None).type in {"cpu", "cuda"}


def test_from_pretrained_downloads_a_hub_id_but_not_a_missing_local_path(monkeypatch, tmp_path):
    from marcello.classifier import model as module

    asked = []
    monkeypatch.setattr(module, "snapshot_download", lambda r: asked.append(r) or str(tmp_path))
    # tmp_path has no config.json, so both calls stop right after resolving the path
    with pytest.raises(FileNotFoundError):
        module.StyleClassifier.from_pretrained("someone/some-classifier")
    assert asked == ["someone/some-classifier"]
    with pytest.raises(FileNotFoundError):
        module.StyleClassifier.from_pretrained("outputs/classifier/missing")
    assert len(asked) == 1
