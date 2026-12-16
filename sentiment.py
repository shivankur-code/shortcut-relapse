"""Compare fixed sentiment policies on paired review texts. No raw data saved."""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from audit import certify


MODEL = ("https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/"
         "resolve/0b6928efcb76139cae2c6881d49cda67fe119f42/")
DATA = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"


def download(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()


def evaluate(pred, labels):
    result = certify(pred, 2, labels.__getitem__)
    correct = (pred == labels).sum(axis=(1, 2))
    if result.winner != correct.argmax():
        raise AssertionError("Audit disagrees with complete labels")
    return dict(disagreement=int((pred != pred[0]).any(axis=(0, 1)).sum()),
                histogram=int((pred.sum(axis=1) != pred[0].sum(axis=0)).any(axis=0).sum()),
                scores=correct.tolist(), **vars(result))


def benchmark():
    data = download(DATA)
    if hashlib.sha256(data).hexdigest() != "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343":
        raise ValueError("Unexpected UCI archive")
    tokenizer = Tokenizer.from_str(download(MODEL + "tokenizer.json").decode())
    tokenizer.enable_padding(pad_id=0)
    tokenizer.enable_truncation(max_length=512)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(download(MODEL + "onnx/model_quantized.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    results = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for domain in ("amazon_cells", "imdb", "yelp"):
            text = archive.read(f"sentiment labelled sentences/{domain}_labelled.txt").decode()
            # IMDB contains embedded Unicode separators inside reviews.
            rows = [s.rsplit("\t", 1) for s in text.split("\n") if s.strip()]
            labels = np.array([int(y) for _, y in rows])
            if labels.shape != (1000,) or not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Invalid labels: {domain}")
            reviews = [s.strip() for s, _ in rows]
            inputs = reviews + ["Review: " + s for s in reviews]
            margins = []
            for i in range(0, len(inputs), 16):
                batch = tokenizer.encode_batch(inputs[i:i + 16])
                feed = {"input_ids": np.array([e.ids for e in batch], dtype=np.int64),
                        "attention_mask": np.array([e.attention_mask for e in batch], dtype=np.int64)}
                logits, = model.run(None, feed)
                if logits.shape != (len(batch), 2) or not np.isfinite(logits).all():
                    raise ValueError("Unexpected sentiment outputs")
                margins.extend(logits[:, 1] - logits[:, 0])
            m = np.array(margins).reshape(2, -1)
            pooled = np.broadcast_to(m.mean(axis=0), m.shape)
            pred = np.stack([m >= 0, m >= -2, m >= 2, pooled >= 0]).astype(int)
            results[domain] = evaluate(pred, labels)
            print(domain, results[domain])
    return results


if __name__ == "__main__":
    Path(__file__).with_name("sentiment.json").write_text(json.dumps(benchmark(), indent=2) + "\n")
