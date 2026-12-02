import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import preprocess  # noqa: E402
import train_model  # noqa: E402
import predict  # noqa: E402


class TestFakeReviewSystem(unittest.TestCase):
    def test_pattern_extraction_and_cleaning(self):
        patterns = preprocess.extract_simple_patterns("AMAZING PRODUCT!!! Buy now!!!")
        self.assertEqual(patterns["num_exclamations"], 6)
        self.assertGreater(patterns["uppercase_ratio"], 0.3)

        cleaned = preprocess.clean_text("Visit https://example.com 123 Best!")
        self.assertNotIn("https", cleaned)
        self.assertNotIn("123", cleaned)

    def test_synthetic_train_and_predict_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_models = (train_model.MODELS_DIR, train_model.VECTOR_PATH, train_model.MODEL_PATH, train_model.META_PATH)
            orig_pred = (predict.MODELS_DIR, predict.VECTOR_PATH, predict.MODEL_PATH, predict._predictor_singleton)
            try:
                train_model.MODELS_DIR = tmp
                train_model.VECTOR_PATH = str(Path(tmp) / "vectorizer.pkl")
                train_model.MODEL_PATH = str(Path(tmp) / "model.pkl")
                train_model.META_PATH = str(Path(tmp) / "model_meta.json")

                predict.MODELS_DIR = tmp
                predict.VECTOR_PATH = train_model.VECTOR_PATH
                predict.MODEL_PATH = train_model.MODEL_PATH
                predict._predictor_singleton = None

                metrics = train_model.train_and_save(random_state=42)
                self.assertIn("accuracy", metrics)
                self.assertGreater(metrics["n_features"], 10)

                fake_res = predict.predict_review("AMAZING AMAZING AMAZING!!! MUST BUY NOW!!!")
                self.assertIn(fake_res["label_str"], ("Fake", "Real"))
                self.assertIn("reasons", fake_res["explanation"])

                real_res = predict.predict_review("The product arrived on time and setup was easy.")
                self.assertIn(real_res["label_str"], ("Fake", "Real"))
            finally:
                (train_model.MODELS_DIR, train_model.VECTOR_PATH, train_model.MODEL_PATH, train_model.META_PATH) = orig_models
                (predict.MODELS_DIR, predict.VECTOR_PATH, predict.MODEL_PATH, predict._predictor_singleton) = orig_pred


if __name__ == "__main__":
    unittest.main()
