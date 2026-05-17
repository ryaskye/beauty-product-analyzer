"""
Beauty Product Analyzer
-----------------------
A multi-label classification model that predicts whether a beauty product
is vegan, clean, and/or eco-friendly based on its ingredient profile.

Uses scikit-learn's RandomForestClassifier wrapped in a clean OOP interface.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.multioutput import MultiOutputClassifier


FEATURE_COLUMNS = [
    "has_beeswax",
    "has_lanolin",
    "has_parabens",
    "has_sulfates",
    "has_synthetic_fragrance",
    "has_mineral_oil",
    "has_silicone",
    "plant_based_oils",
    "recycled_packaging",
    "cruelty_free_cert",
]

LABEL_COLUMNS = ["vegan", "clean", "eco_friendly"]


class BeautyProductAnalyzer:
    """
    Trains and runs a multi-label classifier on beauty product data.

    Attributes
    ----------
    model : MultiOutputClassifier
        The underlying sklearn classifier.
    feature_columns : list[str]
        Ingredient/attribute features used for prediction.
    label_columns : list[str]
        The labels the model predicts (vegan, clean, eco_friendly).
    """

    def __init__(self):
        self.model = MultiOutputClassifier(
            RandomForestClassifier(n_estimators=100, random_state=42)
        )
        self.feature_columns = FEATURE_COLUMNS
        self.label_columns = LABEL_COLUMNS
        self._is_trained = False

    def load_data(self, filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load a CSV dataset and split into features and labels.

        Parameters
        ----------
        filepath : str
            Path to the CSV file.

        Returns
        -------
        X : pd.DataFrame
            Feature matrix.
        y : pd.DataFrame
            Label matrix.
        """
        df = pd.read_csv(filepath)
        X = df[self.feature_columns]
        y = df[self.label_columns]
        return X, y

    def train(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        """Fit the classifier on the provided feature and label data."""
        self.model.fit(X, y)
        self._is_trained = True

    def evaluate(self, X: pd.DataFrame, y: pd.DataFrame) -> str:
        """
        Return a classification report for the given data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        y : pd.DataFrame
            True labels.

        Returns
        -------
        str
            A formatted classification report.
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before evaluation.")
        predictions = self.model.predict(X)
        report = ""
        for i, label in enumerate(self.label_columns):
            report += f"\n--- {label.upper()} ---\n"
            report += classification_report(y.iloc[:, i], predictions[:, i],
                                            target_names=["Not " + label, label])
        return report

    def predict(self, product: dict) -> dict:
        """
        Predict labels for a single product.

        Parameters
        ----------
        product : dict
            Keys must match FEATURE_COLUMNS. Values are 0 or 1.

        Returns
        -------
        dict
            Predicted labels, e.g. {"vegan": True, "clean": False, "eco_friendly": True}

        Example
        -------
        >>> analyzer = BeautyProductAnalyzer()
        >>> analyzer.train(X, y)
        >>> analyzer.predict({
        ...     "has_beeswax": 0, "has_lanolin": 0, "has_parabens": 0,
        ...     "has_sulfates": 0, "has_synthetic_fragrance": 0,
        ...     "has_mineral_oil": 0, "has_silicone": 0,
        ...     "plant_based_oils": 1, "recycled_packaging": 1,
        ...     "cruelty_free_cert": 1
        ... })
        {'vegan': True, 'clean': True, 'eco_friendly': True}
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        row = pd.DataFrame([product])[self.feature_columns]
        prediction = self.model.predict(row)[0]
        return {label: bool(val) for label, val in zip(self.label_columns, prediction)}

    def predict_batch(self, products: list[dict]) -> list[dict]:
        """
        Predict labels for a list of products.

        Parameters
        ----------
        products : list[dict]
            Each dict must match FEATURE_COLUMNS.

        Returns
        -------
        list[dict]
            One result dict per product.
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        df = pd.DataFrame(products)[self.feature_columns]
        predictions = self.model.predict(df)
        return [
            {label: bool(val) for label, val in zip(self.label_columns, row)}
            for row in predictions
        ]


def main():
    print("Beauty Product Analyzer")
    print("=" * 40)

    analyzer = BeautyProductAnalyzer()

    # Load data
    X, y = analyzer.load_data("products.csv")
    print(f"Loaded {len(X)} products with {len(FEATURE_COLUMNS)} features.\n")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    analyzer.train(X_train, y_train)
    print("Model trained.\n")

    # Evaluate
    print("Evaluation on test set:")
    print(analyzer.evaluate(X_test, y_test))

    # Predict a single product
    print("\nSingle product prediction:")
    new_product = {
        "has_beeswax": 0,
        "has_lanolin": 0,
        "has_parabens": 0,
        "has_sulfates": 0,
        "has_synthetic_fragrance": 0,
        "has_mineral_oil": 0,
        "has_silicone": 0,
        "plant_based_oils": 1,
        "recycled_packaging": 1,
        "cruelty_free_cert": 1,
    }
    result = analyzer.predict(new_product)
    print("Product features:", new_product)
    print("Predicted labels:", result)


if __name__ == "__main__":
    main()
