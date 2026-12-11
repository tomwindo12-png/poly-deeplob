"""Behavioral checks for the existing model and the new synthetic demo wrapper."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from polymarket_deeplob.demo import HORIZONS_MS, run_demo, synthetic_windows
from polymarket_deeplob.inference import predict_window
from polymarket_deeplob.model import CLASSES, NORMALIZATION, DeepLOB, load_checkpoint, transform_features


class ResearchDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def make_checkpoint(self, directory):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            model = DeepLOB(channels=2, hidden=4).eval()
        metadata = {
            "checkpoint_version": 1, "normalization": NORMALIZATION, "classes": CLASSES,
            "architecture": model.architecture, "state_dict": model.state_dict(),
            "config": {"feature_version": "lob_top10_mask_v1", "history": 6,
                       "outcome": "UP", "horizons_ms": HORIZONS_MS},
            "synthetic_demo": True,
        }
        path = Path(directory) / "model.pt"
        torch.save(metadata, path)
        return model, metadata, path

    def test_preprocessing_preserves_presence_and_ignores_missing_fillers(self):
        features = np.full((2, 6, 40), 0.5, dtype=np.float32)
        features[..., 1::2] = np.expm1(2.0)
        mask = np.ones_like(features)
        mask[..., :4] = 0
        expected = transform_features(features, mask)
        changed = features.copy()
        changed[..., :4] = 200.0
        np.testing.assert_array_equal(transform_features(changed, mask), expected)
        self.assertEqual(expected.shape, (2, 2, 6, 40))
        np.testing.assert_array_equal(expected[:, 1], mask)
        np.testing.assert_array_equal(expected[:, 0, :, :4], 0)
        np.testing.assert_allclose(expected[:, 0, :, 5::2], 0.2, rtol=1e-6)
        np.testing.assert_array_equal(features[..., 0], 0.5)

    def test_preprocessing_rejects_invalid_inputs(self):
        features = np.ones((6, 40), dtype=np.float32)
        mask = np.ones_like(features)
        for bad in (features[:, :-1], np.full_like(features, np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                transform_features(bad, mask)
        with self.assertRaises(ValueError):
            transform_features(features, mask * 0.5)
        features[0, 1] = -1
        with self.assertRaises(ValueError):
            transform_features(features, mask)

    def test_existing_model_outputs_five_heads_and_finite_gradients(self):
        features, mask, labels = synthetic_windows(4, 6, seed=1)
        model = DeepLOB(channels=2, hidden=4)
        logits = model(torch.from_numpy(transform_features(features, mask)))
        self.assertEqual(tuple(logits.shape), (4, 5, 3))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 3), torch.from_numpy(labels).reshape(-1))
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_checkpoint_reload_preserves_logits_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            model, _, path = self.make_checkpoint(folder)
            loaded, metadata = load_checkpoint(path)
            self.assertFalse(loaded.training)
            self.assertTrue(metadata["synthetic_demo"])
            features, mask, _ = synthetic_windows(3, 6, seed=9)
            x = torch.from_numpy(transform_features(features, mask))
            with torch.inference_mode():
                torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)

    def test_inference_rejects_checkpoint_schema_mismatches(self):
        with tempfile.TemporaryDirectory() as folder:
            _, metadata, path = self.make_checkpoint(folder)
            features, mask, _ = synthetic_windows(1, 6, seed=8)
            window = Path(folder) / "window.npz"
            np.savez(window, features=features[0], mask=mask[0])
            cases = [("checkpoint_version", 2), ("normalization", "different"),
                     ("classes", ["UP", "FLAT", "DOWN"]),
                     ("config", {**metadata["config"], "feature_version": "different"})]
            for key, value in cases:
                with self.subTest(key=key):
                    torch.save({**metadata, key: value}, path)
                    with self.assertRaises(ValueError):
                        predict_window(path, window)

    def test_inference_rejects_incorrect_window_and_returns_distributions(self):
        with tempfile.TemporaryDirectory() as folder:
            _, _, path = self.make_checkpoint(folder)
            features, mask, _ = synthetic_windows(1, 6, seed=8)
            window = Path(folder) / "window.npz"
            for values in ({"features": features[0], "mask": mask[0], "extra": np.array(1)},
                           {"features": features[0, :-1], "mask": mask[0, :-1]}):
                np.savez(window, **values)
                with self.assertRaises(ValueError):
                    predict_window(path, window)
            np.savez(window, features=features[0], mask=mask[0])
            prediction = predict_window(path, window)
            self.assertEqual(prediction["classes"], CLASSES)
            self.assertEqual([head["horizon_ms"] for head in prediction["horizons"]], HORIZONS_MS)
            for head in prediction["horizons"]:
                probabilities = head["probabilities"]
                self.assertEqual(list(probabilities), CLASSES)
                self.assertTrue(all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values()))
                self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)

    def test_generator_repeats_only_with_same_seed_and_books_are_ordered(self):
        first = synthetic_windows(10, 6, seed=5)
        repeat = synthetic_windows(10, 6, seed=5)
        other = synthetic_windows(10, 6, seed=6)
        for actual, expected in zip(first, repeat):
            np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.array_equal(first[0], other[0]))
        features, mask, labels = first
        self.assertEqual(labels.shape, (10, 5))
        self.assertTrue(np.isin(labels, [0, 1, 2]).all())
        self.assertTrue(np.isin(mask, [0, 1]).all())
        self.assertTrue(np.isfinite(features).all())
        for sample, presence in zip(features, mask):
            for row, present in zip(sample.reshape(6, 10, 4), presence.reshape(6, 10, 4)):
                selected = row[present[:, 0] == 1]
                self.assertTrue((selected[:, 0] < selected[:, 2]).all())
                self.assertTrue((np.diff(selected[:, 0]) < 0).all())
                self.assertTrue((np.diff(selected[:, 2]) > 0).all())

    def test_demo_trains_reloads_and_is_deterministic(self):
        settings = dict(epochs=2, train_samples=12, validation_samples=6, history=6,
                        batch_size=4, channels=2, hidden=4, seed=7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = run_demo(root / "one", **settings)
            repeat = run_demo(root / "two", **settings)
            self.assertEqual(first, repeat)
            self.assertEqual(first["checkpoint_reload_max_abs_difference"], 0)
            self.assertIn("SYNTHETIC", first["notice"])
            self.assertEqual(len(first["history"]), 2)
            self.assertEqual({p.name for p in (root / "one").iterdir()},
                             {"synthetic_model.pt", "synthetic_window.npz", "synthetic_report.json"})
            with (root / "one" / "synthetic_report.json").open(encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), first)
            trained, _ = load_checkpoint(root / "one" / "synthetic_model.pt")
            repeated, _ = load_checkpoint(root / "two" / "synthetic_model.pt")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                initial = DeepLOB(channels=2, hidden=4)
            changed = False
            for key, values in trained.state_dict().items():
                torch.testing.assert_close(values, repeated.state_dict()[key], rtol=0, atol=0)
                changed |= not torch.equal(values, initial.state_dict()[key])
            self.assertTrue(changed, "The demo must actually update model weights")

    def test_demo_never_overwrites_existing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "keep.txt"
            existing.write_text("keep me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_demo(folder)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep me")
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["keep.txt"])

    def test_invalid_settings_do_not_create_an_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "not-created"
            for settings in ({"epochs": 0}, {"lr": float("nan")}, {"channels": -2}, {"seed": -1}):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    run_demo(output, **settings)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
