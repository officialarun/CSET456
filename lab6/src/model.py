"""Multi-layer perceptron built from a list of hidden layer sizes."""

from torch import nn

from data import NUM_CLASSES

INPUT_DIM = 2
# Small output weights give near-uniform predictions before training,
# so every layout starts from the same loss, about ln(3).
OUTPUT_GAIN = 0.1


def build_mlp(hidden_layers, input_dim=INPUT_DIM, output_dim=NUM_CLASSES):
    """tanh MLP with Xavier-uniform weights and zero biases.

    The output layer returns raw logits (CrossEntropyLoss applies softmax).
    Seed with torch.manual_seed() before calling for reproducible weights.
    """
    sizes = [input_dim, *hidden_layers, output_dim]
    modules = []

    for position, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        is_output = position == len(sizes) - 2
        linear = nn.Linear(n_in, n_out)
        gain = OUTPUT_GAIN if is_output else nn.init.calculate_gain("tanh")
        nn.init.xavier_uniform_(linear.weight, gain=gain)
        nn.init.zeros_(linear.bias)
        modules.append(linear)
        if not is_output:
            modules.append(nn.Tanh())

    return nn.Sequential(*modules)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expected_parameters(hidden_layers, input_dim=INPUT_DIM, output_dim=NUM_CLASSES):
    """Hand formula: each dense layer has n_in * n_out weights and n_out biases."""
    sizes = [input_dim, *hidden_layers, output_dim]
    return sum((n_in + 1) * n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))


def layout_name(hidden_layers):
    return "-".join(str(size) for size in hidden_layers) or "linear"
