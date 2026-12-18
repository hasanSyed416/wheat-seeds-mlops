"""Run with `python -m unittest discover -s tests -v` after training."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import unittest
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from schema import ROOT, FEATURES, CLASSES

class ProjectTests(unittest.TestCase):
    def test_dataset(self):
        raw=pd.read_csv(ROOT/'data/train_seeds.csv')
        self.assertEqual(raw.shape,(199,8)); self.assertEqual(raw['Type'].value_counts().to_dict(),{1:66,2:68,3:65})
    def test_model_reloads_and_matches_reported_predictions(self):
        frame=pd.read_csv(ROOT/'artifacts/test_predictions.csv')
        model=tf.keras.models.load_model(ROOT/'artifacts/model.keras',compile=False)
        scores=model(frame[FEATURES].to_numpy(np.float32),training=False).numpy()
        self.assertEqual(scores.shape,(len(frame),3)); np.testing.assert_allclose(scores.sum(axis=1),1,atol=1e-6)
        np.testing.assert_allclose(scores,frame[['p_'+c for c in CLASSES]].to_numpy(),atol=1e-6)
        metrics=json.loads((ROOT/'artifacts/metrics.json').read_text())
        self.assertAlmostEqual(float((frame.variety==frame.prediction).mean()),metrics['accuracy'])
    def test_streamlit_inference(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run(); self.assertFalse(app.exception)
        app.button[0].click().run(); self.assertFalse(app.exception)
        self.assertTrue(any(m.label=='Predicted wheat variety' and m.value in CLASSES for m in app.metric))
        app.selectbox[0].select('Rosa').run(); app.button[0].click().run(); self.assertFalse(app.exception)
        self.assertTrue(any(m.label=='Predicted wheat variety' for m in app.metric))
        app.number_input(key='feature_compactness').set_value(1.1); app.button[0].click().run(); self.assertFalse(app.exception)
        self.assertTrue(any('Compactness' in e.value for e in app.error))
if __name__=='__main__': unittest.main()
