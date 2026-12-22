import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VALID_NUCLEOTIDES = "ACGU"


MIN_LENGTH = 5
MAX_LENGTH = 50


EMBED_DIM = 4
KEY_DIM = 4


HEATMAP_PATH = os.path.join(
    "outputs", "figures", "attention_heatmap.png"
)

nucleotide_encoding = {
    "A": [1, 0, 0, 0],
    "C": [0, 1, 0, 0],
    "G": [0, 0, 1, 0],
    "U": [0, 0, 0, 1]
}


def encode_sequence(sequence):
    """Check an RNA sequence and convert it into numbers."""

    
    if not isinstance(sequence, str):
        raise TypeError("Please enter the sequence as a string.")

    
    if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
        raise ValueError(
            f"Sequence length must be between "
            f"{MIN_LENGTH} and {MAX_LENGTH} characters."
        )

    
    sequence = sequence.upper()

   
    wrong_letters = [
        letter for letter in sequence
        if letter not in VALID_NUCLEOTIDES
    ]

    if wrong_letters:
        raise ValueError(
            f"Invalid nucleotide(s): {wrong_letters}. "
            "Please use only A, C, G, and U."
        )

    
    encoded_sequence = np.array(
        [nucleotide_encoding[letter] for letter in sequence],
        dtype=np.float32
    )

    
    assert encoded_sequence.shape == (len(sequence), EMBED_DIM)

    return encoded_sequence

random_generator = np.random.default_rng(42)

query_matrix = random_generator.normal(
    0, 0.1, (EMBED_DIM, KEY_DIM)
)

key_matrix = random_generator.normal(
    0, 0.1, (EMBED_DIM, KEY_DIM)
)

value_matrix = random_generator.normal(
    0, 0.1, (EMBED_DIM, EMBED_DIM)
)


def self_attention(sequence):
    """Calculate how much attention each nucleotide gives to the others."""
    encoded_sequence = encode_sequence(sequence)

    
    query = encoded_sequence @ query_matrix
    key = encoded_sequence @ key_matrix
    value = encoded_sequence @ value_matrix

    
    scores = query @ key.T

    
    scores = scores / np.sqrt(KEY_DIM)

    scores = scores - np.max(
        scores, axis=1, keepdims=True
    )

    exp_scores = np.exp(scores)

    attention_weights = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    
    expected_shape = (len(sequence), len(sequence))

    if attention_weights.shape != expected_shape:
        raise RuntimeError(
            f"Expected attention matrix {expected_shape}, "
            f"but received {attention_weights.shape}."
        )

    
    row_totals = attention_weights.sum(axis=1)

    if not np.allclose(
        row_totals, 1.0, rtol=1e-7, atol=1e-8
    ):
        raise RuntimeError(
            "Attention weights are not properly normalized."
        )

    
    return attention_weights


def save_attention_heatmap(
    sequence,
    attention_weights,
    output_path=HEATMAP_PATH
):
    """Create a heatmap and save it as a PNG image."""

    sequence = sequence.upper()
    sequence_length = len(sequence)

    
    expected_shape = (sequence_length, sequence_length)

    if attention_weights.shape != expected_shape:
        raise ValueError(
            f"The attention matrix must have shape {expected_shape}."
        )

    
    folder = os.path.dirname(output_path)

    if folder:
        os.makedirs(folder, exist_ok=True)

    
    positions = np.arange(1, sequence_length + 1)

   
    figure_size = max(7, min(14, sequence_length * 0.4))

    figure, axis = plt.subplots(
        figsize=(figure_size, figure_size)
    )

    
    heatmap = axis.imshow(
        attention_weights,
        cmap="viridis",
        interpolation="nearest",
        aspect="auto"
    )

    
    axis.set_title("mRNA Self-Attention Heatmap")
    axis.set_xlabel("Key: Nucleotide Receiving Attention")
    axis.set_ylabel("Query: Nucleotide Giving Attention")

    axis.set_xticks(positions - 1)
    axis.set_yticks(positions - 1)

    axis.set_xticklabels(positions)
    axis.set_yticklabels(positions)

    
    color_scale = figure.colorbar(heatmap, ax=axis)
    color_scale.set_label("Attention Weight")

    figure.tight_layout()

   
    try:
        figure.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )
    finally:
        plt.close(figure)

    
    if not os.path.isfile(output_path):
        raise RuntimeError("The heatmap image was not created.")

    if os.path.getsize(output_path) == 0:
        raise RuntimeError("The saved heatmap file is empty.")

    
    try:
        saved_image = plt.imread(output_path)

        if saved_image.size == 0:
            raise ValueError("The image has no pixel data.")

    except Exception as error:
        raise RuntimeError(
            f"The heatmap could not be opened: {error}"
        ) from error

    print("\nFR-2.5 PASSED: Heatmap saved successfully.")
    print("Image location:", os.path.abspath(output_path))

    return output_path


def test_encoding():

    sequence = "ACGUA"
    encoded = encode_sequence(sequence)

    assert encoded.shape == (5, 4)

    print("\nFR-2.1 PASSED")
    print("Original sequence:", sequence)
    print("Encoded shape:", encoded.shape)
    print(encoded)


def test_invalid_characters():

   
    try:
        encode_sequence("ACGX")
    except ValueError:
        print("\nACGX correctly rejected.")
    else:
        raise AssertionError("ACGX should have been rejected.")

   
    try:
        encode_sequence("ACGXA")
    except ValueError as error:
        assert "Invalid nucleotide" in str(error)
        print("ACGXA correctly rejected:", error)
    else:
        raise AssertionError("ACGXA should have been rejected.")

    print("FR-2.2 PASSED")


def test_attention_shape():

    sequences = [
        "ACGUA",
        "ACGUACG",
        "ACGUACGUACGUACG",
        "A" * 50
    ]

    for sequence in sequences:
        weights = self_attention(sequence)

        assert weights.shape == (
            len(sequence), len(sequence)
        )

        print(
            f"Sequence length: {len(sequence)}, "
            f"attention shape: {weights.shape}"
        )

    print("FR-2.3 PASSED")


def test_attention_normalization():

    sequences = [
        "ACGUA",
        "ACGUACG",
        "ACGUACGUACGUACG",
        "A" * 50,
        "U" * 50,
        "ACGU" * 12 + "AC"
    ]

    for sequence in sequences:
        weights = self_attention(sequence)

        row_totals = weights.sum(axis=1)

        assert np.allclose(
            row_totals, 1.0, rtol=1e-7, atol=1e-8
        ), "At least one attention row does not sum to 1."

        print(
            f"Length {len(sequence)}: "
            "all attention rows sum to approximately 1."
        )

    print("FR-2.4 PASSED")


def test_input_validation():

    
    try:
        encode_sequence("ACG")
    except ValueError:
        print("\nShort sequence correctly rejected.")
    else:
        raise AssertionError("Short sequence should be rejected.")

    
    try:
        encode_sequence("A" * 51)
    except ValueError:
        print("Long sequence correctly rejected.")
    else:
        raise AssertionError("Long sequence should be rejected.")

    
    try:
        encode_sequence(12345)
    except TypeError:
        print("Non-string input correctly rejected.")
    else:
        raise AssertionError("Non-string input should be rejected.")

    
    assert encode_sequence("acgua").shape == (5, 4)

    print("Additional input validation PASSED")


def test_heatmap():

    
    sequence = "ACGUACGUACGUACG"

    weights = self_attention(sequence)

    image_path = save_attention_heatmap(
        sequence, weights
    )

    assert weights.shape == (15, 15)
    assert os.path.isfile(image_path)
    image = plt.imread(image_path)
    assert image.size > 0

    print("FR-2.5 PASSED")
    print("Attention matrix shape:", weights.shape)
    print("Heatmap image opens correctly.")

def run_tests():

    print("=" * 55)
    print("mRNA-VIP ATTENTION ENGINE")
    print("Testing requirements FR-2.1 to FR-2.5")
    print("=" * 55)

    test_encoding()
    test_invalid_characters()
    test_attention_shape()
    test_attention_normalization()
    test_input_validation()
    test_heatmap()

    print("\n" + "=" * 55)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 55)


if __name__ == "__main__":
    run_tests()