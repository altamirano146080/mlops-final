"""Feature selection and naming for the breast-cancer classification model."""

FEATURE_COLUMNS = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean concavity",
    "mean concave points",
    "worst radius",
)

INPUT_FIELDS = tuple(column.replace(" ", "_") for column in FEATURE_COLUMNS)


def load_dataset():
    """Return selected Wisconsin breast-cancer features and malignant labels."""
    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer()
    indices = [dataset.feature_names.tolist().index(name) for name in FEATURE_COLUMNS]
    features = dataset.data[:, indices]
    targets = (dataset.target == 0).astype(int)
    return features, targets
