# Beauty Product Analyzer

A multi-label machine learning classifier that predicts whether a beauty product is **vegan**, **clean**, and/or **eco-friendly** based on its ingredient and packaging profile.

Built with Python and scikit-learn using a Random Forest model wrapped in an object-oriented interface.

---

## How It Works

Each product is represented as a binary feature vector describing its ingredient and certification profile (e.g. presence of beeswax, parabens, sulfates, plant-based oils, recycled packaging). The model learns to predict three independent labels simultaneously using `MultiOutputClassifier`.

**Labels predicted:**
- `vegan` — contains no animal-derived ingredients
- `clean` — free of common harmful or synthetic additives
- `eco_friendly` — uses sustainable ingredients and packaging

---

## Project Structure

```
beauty-product-analyzer/
├── beauty_classifier.py   # BeautyProductAnalyzer class + demo
├── products.csv           # Sample dataset (30 products, 10 features)
└── README.md
```

---

## Usage

```python
from beauty_classifier import BeautyProductAnalyzer

analyzer = BeautyProductAnalyzer()
X, y = analyzer.load_data("products.csv")
analyzer.train(X, y)

product = {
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

print(analyzer.predict(product))
# Output: {'vegan': True, 'clean': True, 'eco_friendly': True}
```

**Run the demo:**
```bash
python beauty_classifier.py
```

---

## Features

| Feature | Description |
|---|---|
| `has_beeswax` | Contains beeswax (not vegan) |
| `has_lanolin` | Contains lanolin (not vegan) |
| `has_parabens` | Contains parabens (not clean) |
| `has_sulfates` | Contains sulfates (not clean) |
| `has_synthetic_fragrance` | Contains synthetic fragrance (not clean) |
| `has_mineral_oil` | Contains mineral oil (not clean) |
| `has_silicone` | Contains silicone |
| `plant_based_oils` | Uses plant-derived oils |
| `recycled_packaging` | Uses recycled or sustainable packaging |
| `cruelty_free_cert` | Holds a cruelty-free certification |

---

## Requirements

```
scikit-learn
pandas
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Extending the Project

- Swap in a real product dataset (e.g. from Open Beauty Facts)
- Add more features such as certifications (USDA Organic, Leaping Bunny)
- Try other classifiers (LogisticRegression, GradientBoosting) and compare performance
- Build a simple web front end to let users input ingredients and get predictions
