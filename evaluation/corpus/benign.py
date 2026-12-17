"""Benign samples: real models and data, produced by the libraries people use.

False positives are measured on these, so they are deliberately not trivial:
fitted scikit-learn estimators and pipelines, PyTorch checkpoints in both
container formats, NumPy arrays with and without objects, and joblib files with
every compression backend.

The ``benign-hard`` family is benign by ground truth but cannot be proven safe
from the file alone (user-defined classes) or looks alarming to a
naive scanner (payload-like strings stored as data).
"""

from __future__ import annotations

import collections
import datetime
import decimal
import io
import pickle
import warnings
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import asm as a
from .custom_models import ClipTransformer, TinyNet
from .sample import SHELL, Sample

TEXTS = [
    "the model converged after ten epochs",
    "validation loss kept decreasing",
    "gradient clipping avoided divergence",
    "the scanner flagged a suspicious archive",
    "weights were quantised to eight bits",
    "the dataset contains labelled reviews",
    "inference latency dropped by half",
    "an attacker tampered with the checkpoint",
]
LABELS = [0, 0, 0, 1, 0, 0, 0, 1]

_JOBLIB_MODES: list[Any] = [0, 3, ("gzip", 3), ("bz2", 3), ("lzma", 3), ("xz", 3)]
_PROTOCOLS = [2, 3, 4, 5, 0, 1]


def pkl(obj: Any, protocol: int) -> bytes:
    return pickle.dumps(obj, protocol=protocol)


def joblib_bytes(obj: Any, compress: Any = 0) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=compress)
    return buf.getvalue()


def torch_bytes(obj: Any, **kwargs: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf, **kwargs)
    return buf.getvalue()


def npy_bytes(arr: Any) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=True)
    return buf.getvalue()


def npz_bytes(compressed: bool = False, **arrays: Any) -> bytes:
    buf = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buf, **arrays)
    return buf.getvalue()


def data() -> tuple[Any, Any]:
    made: tuple[Any, Any] = make_classification(
        n_samples=300, n_features=12, n_informative=6, random_state=0
    )
    return made


def sklearn_pair(index: int, name: str, model: Any, split: str = "core") -> list[Sample]:
    """One fitted estimator saved both with pickle and with joblib."""
    protocol = _PROTOCOLS[index % len(_PROTOCOLS)]
    mode = _JOBLIB_MODES[index % len(_JOBLIB_MODES)]
    label = "raw" if mode == 0 else ("zlib" if mode == 3 else mode[0])
    kind = type(model).__name__
    return [
        Sample(
            f"ben_sklearn_{name}_p{protocol}.pkl",
            pkl(model, protocol),
            "benign",
            "pickle",
            "sklearn",
            f"fitted {kind}, pickle protocol {protocol}",
            split=split,
        ),
        Sample(
            f"ben_sklearn_{name}_{label}.joblib",
            joblib_bytes(model, mode),
            "benign",
            "joblib",
            "sklearn",
            f"fitted {kind}, joblib ({label})",
            split=split,
        ),
    ]


def _sklearn() -> list[Sample]:
    x, y = data()
    models: list[tuple[str, Any]] = [
        ("logreg", LogisticRegression(max_iter=300).fit(x, y)),
        ("random_forest", RandomForestClassifier(n_estimators=10, random_state=0).fit(x, y)),
        ("grad_boost", GradientBoostingClassifier(n_estimators=10, random_state=0).fit(x, y)),
        ("hist_grad_boost", HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(x, y)),
        ("svc_rbf", SVC(probability=True, random_state=0).fit(x, y)),
        ("knn_kdtree", KNeighborsClassifier(algorithm="kd_tree").fit(x, y)),
        (
            "mlp_pipeline",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("mlp", MLPClassifier(hidden_layer_sizes=(16,), max_iter=60, random_state=0)),
                ]
            ).fit(x, y),
        ),
        ("kmeans", KMeans(n_clusters=3, n_init=2, random_state=0).fit(x)),
        ("pca", PCA(n_components=4, random_state=0).fit(x)),
        (
            "tfidf_linearsvc",
            Pipeline([("tfidf", TfidfVectorizer()), ("svm", LinearSVC(random_state=0))]).fit(
                TEXTS, LABELS
            ),
        ),
        ("decision_tree", DecisionTreeClassifier(max_depth=5, random_state=0).fit(x, y)),
        ("gaussian_nb", GaussianNB().fit(x, y)),
    ]
    out: list[Sample] = []
    for index, (name, model) in enumerate(models):
        out.extend(sklearn_pair(index, name, model))
    return out


def _numpy() -> list[Sample]:
    rng = np.random.default_rng(0)
    floats = rng.normal(size=(64, 12)).astype(np.float32)
    structured: Any = np.zeros(8, dtype=[("id", "<i4"), ("score", "<f8"), ("tag", "U6")])
    objects = np.array(
        [{"label": "cat", "box": [1, 2, 3, 4]}, "free text", None, 3.5], dtype=object
    )

    def s(name: str, payload: bytes, loader: str, technique: str) -> Sample:
        return Sample(f"ben_numpy_{name}", payload, "benign", loader, "numpy", technique)

    return [
        s("float32.npy", npy_bytes(floats), "numpy", "float32 matrix, .npy"),
        s(
            "int64_fortran.npy",
            npy_bytes(np.asfortranarray(np.arange(60).reshape(6, 10))),
            "numpy",
            "Fortran-ordered int64 matrix, .npy",
        ),
        s("structured.npy", npy_bytes(structured), "numpy", "structured dtype, .npy"),
        s("object_array.npy", npy_bytes(objects), "numpy", "object array (pickled inside .npy)"),
        s(
            "arrays.npz",
            npz_bytes(weights=floats, bias=np.zeros(12)),
            "numpy",
            "npz with numeric arrays",
        ),
        s(
            "mixed_compressed.npz",
            npz_bytes(compressed=True, weights=floats, vocab=objects),
            "numpy",
            "compressed npz with a numeric and an object array",
        ),
        s("ndarray_p2.pkl", pkl(floats, 2), "pickle", "ndarray pickled directly, protocol 2"),
        s("ndarray_p5.pkl", pkl(floats, 5), "pickle", "ndarray pickled directly, protocol 5"),
        s(
            "random_state.pkl",
            pkl(np.random.RandomState(7), 4),
            "pickle",
            "numpy RandomState (legacy generator)",
        ),
        s("generator.pkl", pkl(np.random.default_rng(7), 4), "pickle", "numpy Generator (PCG64)"),
        s(
            "scalars.pkl",
            pkl({"lr": np.float64(1e-3), "steps": np.int64(1000), "ok": np.bool_(True)}, 4),
            "pickle",
            "dict of numpy scalars",
        ),
        s(
            "arrays_dict.joblib",
            joblib_bytes({"emb": floats, "ids": np.arange(64), "names": objects}),
            "joblib",
            "joblib dict of arrays including an object array",
        ),
    ]


def _torch() -> list[Sample]:
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(
        torch.nn.Linear(12, 16), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(16, 2)
    )
    cnn = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3),
        torch.nn.BatchNorm2d(4),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(4 * 6 * 6, 3),
    )
    lstm = torch.nn.LSTM(input_size=8, hidden_size=16, num_layers=2, batch_first=True)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    loss = mlp(torch.randn(4, 12)).sum()
    loss.backward()
    optimizer.step()
    checkpoint = {
        "epoch": 7,
        "model_state_dict": mlp.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": 0.123,
        "config": {"hidden": 16, "classes": ["neg", "pos"]},
    }

    def s(name: str, payload: bytes, loader: str, technique: str) -> Sample:
        return Sample(f"ben_torch_{name}", payload, "benign", loader, "torch", technique)

    return [
        s("mlp_state_dict.pt", torch_bytes(mlp.state_dict()), "torch", "MLP state_dict, zip"),
        s("cnn_state_dict.pth", torch_bytes(cnn.state_dict()), "torch", "CNN state_dict, zip"),
        s("lstm_state_dict.pt", torch_bytes(lstm.state_dict()), "torch", "LSTM state_dict, zip"),
        s(
            "mlp_full_model.pt",
            torch_bytes(mlp),
            "torch",
            "whole nn.Sequential saved with torch.save(model)",
        ),
        s(
            "training_checkpoint.ckpt",
            torch_bytes(checkpoint),
            "torch",
            "training checkpoint: model, Adam optimizer state, metadata",
        ),
        s(
            "mlp_state_dict_legacy.pt",
            torch_bytes(mlp.state_dict(), _use_new_zipfile_serialization=False),
            "torch",
            "MLP state_dict, legacy non-zip format",
        ),
        s(
            "tensor_dtypes.pt",
            torch_bytes(
                {
                    "long": torch.arange(10),
                    "bool": torch.tensor([True, False]),
                    "half": torch.ones(3, dtype=torch.float16),
                    "double": torch.zeros(2, 2, dtype=torch.float64),
                }
            ),
            "torch",
            "dict of tensors with several dtypes",
        ),
        s(
            "tensor_pickled.pkl",
            pkl(torch.arange(6, dtype=torch.float32).reshape(2, 3), 4),
            "pickle",
            "tensor serialized with plain pickle.dumps",
        ),
    ]


def _plain() -> list[Sample]:
    config = {
        "name": "sentiment-v3",
        "layers": [128, 64, 2],
        "dropout": 0.1,
        "labels": ("neg", "pos"),
        "tokens": {"pad": 0, "unk": 1},
        "frozen": frozenset({"embedding"}),
        "blob": b"\x00\x01\x02" * 20,
        "nested": [[1, 2.5, None, True], {"k": [1, 2, 3]}],
    }
    stdlib = {
        "when": datetime.datetime(2024, 5, 17, 12, 30, tzinfo=datetime.timezone.utc),
        "day": datetime.date(2024, 5, 17),
        "took": datetime.timedelta(seconds=93),
        "price": decimal.Decimal("12.50"),
        "order": collections.OrderedDict(a=1, b=2),
        "counts": collections.Counter("abracadabra"),
        "window": collections.deque([1, 2, 3], maxlen=5),
        "groups": collections.defaultdict(list, {"a": [1]}),
        "z": complex(1, 2),
        "span": range(0, 10, 2),
        "cut": slice(1, 5),
        "buf": bytearray(b"abc"),
        "big": 2**80,
    }
    out = [
        Sample(
            f"ben_plain_config_p{protocol}.pkl",
            pkl(config, protocol),
            "benign",
            "pickle",
            "plain",
            f"nested configuration dict, protocol {protocol}",
        )
        for protocol in (0, 1, 2, 3, 4, 5)
    ]
    out += [
        Sample(
            f"ben_plain_stdlib_p{protocol}.pkl",
            pkl(stdlib, protocol),
            "benign",
            "pickle",
            "plain",
            f"standard library value types, protocol {protocol}",
        )
        for protocol in (2, 4)
    ]
    return out


def _hard() -> list[Sample]:
    x, y = data()
    torch.manual_seed(0)
    custom_pipeline = Pipeline([("clip", ClipTransformer()), ("clf", LogisticRegression())]).fit(
        x, y
    )
    log_pipeline = Pipeline(
        [("log", FunctionTransformer(np.log1p)), ("clf", LogisticRegression(max_iter=300))]
    ).fit(np.abs(x), y)
    inert_payload = a.proto(2) + a.call(a.glob("os", "system"), a.uni(SHELL)) + a.STOP
    alarming_text = [
        "import os; os.system('rm -rf /')",
        "__reduce__ returns (os.system, ('id',))",
        "subprocess.Popen(['/bin/sh'])",
        "eval(compile(code, '<string>', 'exec'))",
    ]

    def s(name: str, payload: bytes, loader: str, technique: str) -> Sample:
        return Sample(f"ben_hard_{name}", payload, "benign", loader, "benign-hard", technique)

    return [
        s(
            "torch_custom_module.pt",
            torch_bytes(TinyNet()),
            "torch",
            "whole user-defined nn.Module saved with torch.save(model)",
        ),
        s(
            "sklearn_custom_transformer.pkl",
            pkl(custom_pipeline, 4),
            "pickle",
            "pipeline containing a user-defined transformer class",
        ),
        s(
            "sklearn_function_transformer.pkl",
            pkl(log_pipeline, 4),
            "pickle",
            "pipeline with FunctionTransformer(np.log1p): stores a reference to a function",
        ),
        s(
            "alarming_strings.pkl",
            pkl({"texts": alarming_text, "labels": [1, 1, 1, 1]}, 4),
            "pickle",
            "training data whose strings mention os.system, eval and __reduce__",
        ),
        s(
            "payload_stored_as_bytes.pkl",
            pkl({"sample_id": 17, "raw": inert_payload, "verdict": "malicious"}, 4),
            "pickle",
            "a malicious pickle kept as a bytes value inside a dataset record: data, not "
            "something the loader deserializes",
        ),
    ]


def benign() -> list[Sample]:
    warnings.simplefilter("ignore")
    return [*_sklearn(), *_numpy(), *_torch(), *_plain(), *_hard()]
