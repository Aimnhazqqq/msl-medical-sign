"""Build a model from its config section."""
from models.bilstm import BiLSTM
from models.transformer import SignTransformer


def build_model(settings, n_features, n_frames, n_classes):
    """Create the model named in the config."""
    if settings["name"] == "bilstm":
        return BiLSTM(n_features, n_classes, settings["hidden"], settings["layers"], settings["dropout"])
    if settings["name"] == "transformer":
        return SignTransformer(n_features, n_frames, n_classes, settings["stem"], settings["width"],
                               settings["heads"], settings["feedforward"], settings["layers"],
                               settings["dropout"])
    raise ValueError(f"Unknown model: {settings['name']}")


def count_parameters(model):
    """Number of values the model learns."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
