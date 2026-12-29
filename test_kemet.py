"""Local integration tests against the selected checkpoint, without a listening port."""
import base64
import io
import json
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app import app, ROOT
from inference import LIMIT


class KemetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app).__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_startup(self):
        health = self.client.get('/health')
        self.assertEqual(health.status_code, 200, health.text)
        self.assertEqual(health.json()['classes'], 38)
        for path in ['/', '/style.css', '/ui.js', '/grain.svg', '/eye.svg', '/giza.webp', '/docs']:
            self.assertEqual(self.client.get(path).status_code, 200, path)
        self.assertEqual(self.client.get('/deployment/model.pth').status_code, 404)

    def test_guide(self):
        data = self.client.get('/collection').json()
        self.assertEqual(list(data), json.loads((ROOT/'labels/classes.json').read_bytes()))
        self.assertEqual(sum(entry['test']['support'] for entry in data.values()), 819)
        for entry in data.values():
            for key in ('category', 'period', 'context', 'description', 'look_for'):
                self.assertTrue(entry[key])

    def test_examples(self):
        for sample, expected in [('mask', 'Mask of Tutankhamun'),
                                 ('temple', 'The Great Temple of Ramesses II'),
                                 ('pyramids', 'Great Pyramids of Giza'),
                                 ('mosque', 'Muhammad Ali Mosque (Citadel)')]:
            with self.subTest(sample=sample):
                image = self.client.get(f'/examples/{sample}.jpg')
                res = self.client.post('/predict', files={'file': ('example.jpg', image.content, 'image/jpeg')})
                self.assertEqual(res.status_code, 200, res.text)
                result = res.json()
                self.assertEqual(result['prediction'], expected)
                self.assertEqual(result['top_k'][0]['label'], expected)
                scores = [row['score'] for row in result['top_k']]
                self.assertEqual(len(scores), 3)
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertEqual(scores[0], result['confidence'])
                self.assertTrue(0 < sum(scores) <= 1.000001)
                for row in result['top_k']:
                    self.assertTrue(row['info']['description'])

    def test_invalid_input(self):
        large = self.client.post('/predict', files={'file': ('photo.jpg', bytes(LIMIT+1))})
        self.assertEqual(large.status_code, 413)
        buf = io.BytesIO()
        Image.new('RGB', (20, 1)).save(buf, 'PNG')
        for raw in [b'not an image', buf.getvalue()]:
            res = self.client.post('/predict', files={'file': ('photo.png', raw)})
            self.assertEqual(res.status_code, 422)

    def test_model_crop(self):
        raw = (ROOT/'static/giza.webp').read_bytes()
        res = self.client.post('/predict?include_crop=true', files={'file': ('art.webp', raw)})
        self.assertEqual(res.status_code, 200)
        crop = Image.open(io.BytesIO(base64.b64decode(res.json()['crop_png'])))
        self.assertEqual(crop.size, (224, 224))
        resized = Image.open(io.BytesIO(raw)).convert('RGB').resize((384, 256), Image.Resampling.BILINEAR)
        self.assertEqual(crop.tobytes(), resized.crop((80, 16, 304, 240)).tobytes())

    def test_transform(self):
        model = app.state.model
        image = Image.new('RGB', (500, 350), (255, 0, 0))
        x = model.normalize(model.crop(image))
        self.assertEqual(tuple(x.shape), (3, 224, 224))
        self.assertAlmostEqual(float(x[0, 0, 0]), (1-.485)/.229, places=5)
        self.assertAlmostEqual(float(x[2, 0, 0]), -.406/.225, places=5)


if __name__ == '__main__':
    unittest.main()
