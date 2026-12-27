"""Node runs the actual browser inference code, with no npm dependencies."""
import json
from pathlib import Path
import subprocess
import unittest
from model import examples, predict, train


class TestBrowser(unittest.TestCase):
    def test_matching_scores_and_routes(self):
        data = [s for name in ("examples.tsv", "holdout.tsv") for s, _ in examples(name)]
        data += ["???", "wifi WIFI", "a b c", "The air conditioner is broken!", "  change   dates  "]
        source = "".join(Path("docs", name).read_text(encoding="utf8")
                         for name in ("model.js", "predict.js"))
        source += """
        console.log(JSON.stringify(%s.map(text=>{
          const r=classify(text);
          return [r.ranked,route(r,model.minimum).length>0];
        })));
        """ % json.dumps(data)
        rows = json.loads(subprocess.check_output(["node"], input=source, text=True))
        model = train()
        self.assertEqual(len(rows), len(data))
        for text, (ranked, review) in zip(data, rows):
            prediction = predict(model, text)
            self.assertEqual(review, prediction["review"], text)
            for item in ranked:
                self.assertAlmostEqual(item["score"], prediction["scores"][item["label"]], 10, text)
