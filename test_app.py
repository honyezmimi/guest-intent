from tempfile import TemporaryDirectory
import unittest
from fastapi.testclient import TestClient
import app
from model import decide, examples


class TestGuestIntent(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        previous = app.db, app.model
        def restore():
            app.db, app.model = previous
        self.addCleanup(restore)
        app.db = tmp.name + "/test.sqlite"
        self.client = TestClient(app.app)

    def test_disjoint(self):
        keys = lambda name: {t.casefold() for t, _ in examples(name)}
        self.assertFalse(keys("examples.tsv") & keys("holdout.tsv"))

    def test_routing(self):
        r = self.client.post("/predict", json={"text": "The air conditioner is broken"}).json()
        self.assertEqual(r["team"], "Operations")
        self.assertAlmostEqual(sum(r["scores"].values()), 1)
        self.assertFalse(r["review"])

    def test_staff_override(self):
        self.assertTrue(decide({"refund": .98, "maintenance": .02})["review"])

    def test_ambiguous(self):
        self.assertTrue(decide({"maintenance": .56, "availability": .44})["review"])

    def test_invalid(self):
        for text in ("  ", "a"*501):
            self.assertEqual(self.client.post("/predict", json=dict(text=text)).status_code, 422)

    def test_feedback(self):
        def save(text, label):
            return self.client.post("/review", json=dict(text=text, label=label))
        self.assertEqual(save("MY KEY SNAPPED", "maintenance").status_code, 409)
        self.assertEqual(save("handle snapped", "unknown").status_code, 422)
        save("handle snapped", "availability")
        self.assertEqual(save("handle snapped", "maintenance").json()["saved"], 1)
        self.assertEqual(self.client.post("/retrain").json()["examples"], 1)
        self.assertEqual(app.classify(app.Message(text="handle snapped"))["intent"], "maintenance")
