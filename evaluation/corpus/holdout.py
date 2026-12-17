"""Benign hold-out set.

Written after the allowlist was frozen (git tag ``allowlist-freeze``). None of
these estimators, layers or array types was looked at while the allowlist and
the interpreter were being developed, and no allowlist entry was added because
of them. The false positive rate on this set is the honest generalisation
number: the core benign set was the development set.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, KernelPCA, TruncatedSVD
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Perceptron, Ridge, SGDClassifier
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.neighbors import KNeighborsRegressor, LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    QuantileTransformer,
    StandardScaler,
)
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeClassifier

from .benign import LABELS, TEXTS, data, joblib_bytes, npy_bytes, npz_bytes, pkl, torch_bytes
from .sample import Sample

_PROTOCOLS = [4, 5, 2, 3]
_JOBLIB: list[Any] = [0, 3, ("gzip", 3), ("lzma", 3)]


def _sklearn() -> list[Sample]:
    x, y = data()
    xp = np.abs(x)
    cats = np.array([["a", "x"], ["b", "y"], ["a", "y"], ["c", "x"]] * 75, dtype=object)
    mixed = np.hstack([x[:, :3], (x[:, 3:5] > 0).astype(float)])
    column = ColumnTransformer(
        [("num", StandardScaler(), [0, 1, 2]), ("cat", OneHotEncoder(), [3, 4])]
    )
    tree = DecisionTreeClassifier(max_depth=3)
    estimators: list[tuple[str, Any]] = [
        ("extra_trees", ExtraTreesClassifier(n_estimators=8, random_state=0).fit(x, y)),
        ("adaboost", AdaBoostClassifier(n_estimators=8, random_state=0).fit(x, y)),
        ("bagging", BaggingClassifier(tree, n_estimators=5, random_state=0).fit(x, y)),
        ("isolation_forest", IsolationForest(n_estimators=10, random_state=0).fit(x)),
        ("one_class_svm", OneClassSVM(gamma="scale").fit(x)),
        ("gaussian_process", GaussianProcessClassifier(random_state=0).fit(x[:80], y[:80])),
        ("nearest_neighbors_ball", NearestNeighbors(algorithm="ball_tree").fit(x)),
        ("sgd", SGDClassifier(random_state=0).fit(x, y)),
        ("elastic_net", ElasticNet().fit(x, y)),
        ("lda", LinearDiscriminantAnalysis().fit(x, y)),
        ("qda", QuadraticDiscriminantAnalysis(reg_param=0.1).fit(x, y)),
        ("calibrated", CalibratedClassifierCV(LogisticRegression(max_iter=300), cv=3).fit(x, y)),
        (
            "voting",
            VotingClassifier([("lr", LogisticRegression(max_iter=300)), ("dt", tree)]).fit(x, y),
        ),
        ("stacking", StackingClassifier([("dt", tree), ("nb", BernoulliNB())], cv=3).fit(x, y)),
        (
            "column_transformer",
            Pipeline([("prep", column), ("clf", LogisticRegression(max_iter=300))]).fit(mixed, y),
        ),
        (
            "grid_search",
            GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 3]}, cv=3).fit(
                x, y
            ),
        ),
        ("poly_ridge", make_pipeline(PolynomialFeatures(2), Ridge()).fit(x, y)),
        ("kernel_pca", KernelPCA(n_components=3, kernel="rbf").fit(x)),
        ("nmf", NMF(n_components=3, max_iter=200, random_state=0).fit(xp)),
        ("truncated_svd", TruncatedSVD(n_components=3, random_state=0).fit(x)),
        ("gaussian_mixture", GaussianMixture(n_components=2, random_state=0).fit(x)),
        ("isotonic", IsotonicRegression().fit(x[:, 0], y)),
        ("count_nb", make_pipeline(CountVectorizer(), MultinomialNB()).fit(TEXTS, LABELS)),
        (
            "hashing_sgd",
            make_pipeline(HashingVectorizer(n_features=64), SGDClassifier(random_state=0)).fit(
                TEXTS, LABELS
            ),
        ),
        ("hist_gb_regressor", HistGradientBoostingRegressor(max_iter=8).fit(x, y)),
        ("rf_regressor", RandomForestRegressor(n_estimators=6, random_state=0).fit(x, y)),
        ("dbscan", DBSCAN().fit(x)),
        ("agglomerative", AgglomerativeClustering(n_clusters=3).fit(x)),
        ("label_encoder", LabelEncoder().fit(["cat", "dog", "bird"])),
        (
            "scale_discretize",
            make_pipeline(MinMaxScaler(), KBinsDiscretizer(n_bins=4, encode="ordinal")).fit(x),
        ),
        ("imputer", SimpleImputer(strategy="median").fit(x)),
        ("ordinal_encoder", OrdinalEncoder().fit(cats)),
        ("quantile", QuantileTransformer(n_quantiles=50, random_state=0).fit(x)),
        ("select_k_best", SelectKBest(f_classif, k=4).fit(x, y)),
        ("rfe", RFE(LogisticRegression(max_iter=300), n_features_to_select=4).fit(x, y)),
        ("lof_novelty", LocalOutlierFactor(novelty=True).fit(x)),
        ("knn_regressor_brute", KNeighborsRegressor(algorithm="brute").fit(x, y)),
        ("perceptron", Perceptron(random_state=0).fit(x, y)),
    ]
    out: list[Sample] = []
    for index, (name, model) in enumerate(estimators):
        kind = type(model).__name__
        if index % 2 == 0:
            protocol = _PROTOCOLS[(index // 2) % len(_PROTOCOLS)]
            out.append(
                Sample(
                    f"hold_sklearn_{name}_p{protocol}.pkl",
                    pkl(model, protocol),
                    "benign",
                    "pickle",
                    "sklearn",
                    f"fitted {kind}, pickle protocol {protocol}",
                    split="holdout",
                )
            )
        else:
            mode = _JOBLIB[(index // 2) % len(_JOBLIB)]
            label = "raw" if mode == 0 else ("zlib" if mode == 3 else mode[0])
            out.append(
                Sample(
                    f"hold_sklearn_{name}_{label}.joblib",
                    joblib_bytes(model, mode),
                    "benign",
                    "joblib",
                    "sklearn",
                    f"fitted {kind}, joblib ({label})",
                    split="holdout",
                )
            )
    return out


def _torch() -> list[Sample]:
    torch.manual_seed(1)
    encoder = torch.nn.TransformerEncoderLayer(
        d_model=16, nhead=2, dim_feedforward=32, batch_first=True
    )
    gru = torch.nn.GRU(input_size=6, hidden_size=12, bidirectional=True)
    conv = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.MaxPool2d(2),
        torch.nn.GELU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 2),
        torch.nn.Softmax(dim=1),
    )
    bag = torch.nn.ModuleDict(
        {
            "emb": torch.nn.Embedding(50, 8),
            "bag": torch.nn.EmbeddingBag(50, 8),
            "norm": torch.nn.LayerNorm(8),
        }
    )
    params = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(3, 3)) for _ in range(2)])
    linear = torch.nn.Linear(6, 3)
    sgd = torch.optim.SGD(linear.parameters(), lr=0.1, momentum=0.9)
    adamw = torch.optim.AdamW(linear.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(adamw, step_size=5)
    for optimizer in (sgd, adamw):
        optimizer.zero_grad()
        linear(torch.randn(2, 6)).sum().backward()
        optimizer.step()
    scheduler.step()
    checkpoint = {
        "model": linear.state_dict(),
        "opt": adamw.state_dict(),
        "sched": scheduler.state_dict(),
    }
    mixed = {"z": torch.ones(2, dtype=torch.complex64), "p": torch.nn.Parameter(torch.zeros(2))}
    tensors = [torch.randn(2, 2), torch.ones(3, dtype=torch.int8), torch.tensor(1.5)]

    def s(name: str, payload: bytes, technique: str) -> Sample:
        return Sample(
            f"hold_torch_{name}", payload, "benign", "torch", "torch", technique, split="holdout"
        )

    return [
        s("transformer_layer_full.pt", torch_bytes(encoder), "whole TransformerEncoderLayer"),
        s("gru_state_dict.pth", torch_bytes(gru.state_dict()), "bidirectional GRU state_dict"),
        s("conv_full_model.pt", torch_bytes(conv), "whole convolutional nn.Sequential"),
        s("module_dict_full.pt", torch_bytes(bag), "whole nn.ModuleDict with embeddings"),
        s("parameter_list.pt", torch_bytes(params), "whole nn.ParameterList"),
        s("sgd_optimizer_state.pt", torch_bytes(sgd.state_dict()), "SGD with momentum state_dict"),
        s(
            "adamw_scheduler_checkpoint.ckpt",
            torch_bytes(checkpoint),
            "checkpoint with AdamW and StepLR scheduler state",
        ),
        s(
            "conv_full_model_legacy.pt",
            torch_bytes(conv, _use_new_zipfile_serialization=False),
            "whole model in the legacy non-zip format",
        ),
        s("tensor_list.pt", torch_bytes(tensors), "list of tensors"),
        s("complex_and_parameter.pt", torch_bytes(mixed), "complex tensor and a bare Parameter"),
    ]


def _numpy_scipy() -> list[Sample]:
    rng = np.random.default_rng(1)
    dense = rng.normal(size=(20, 6))
    sparse = sp.random(30, 12, density=0.2, random_state=1, format="csr")
    records = np.rec.array(
        [(1, 2.5, "a"), (2, 3.5, "b")], dtype=[("i", "i4"), ("f", "f8"), ("s", "U1")]
    )
    nested = np.array([[1, [2, 3]], {"a": (4, 5)}], dtype=object)

    def s(name: str, payload: bytes, loader: str, technique: str) -> Sample:
        return Sample(
            f"hold_numpy_{name}", payload, "benign", loader, "numpy", technique, split="holdout"
        )

    return [
        s("masked_array.pkl", pkl(np.ma.masked_less(dense, 0), 4), "pickle", "masked array"),
        s(
            "datetime64.npy",
            npy_bytes(np.arange("2024-01", "2024-03", dtype="datetime64[D]")),
            "numpy",
            "datetime64 array, .npy",
        ),
        s("matrix.pkl", pkl(np.matrix(dense[:3, :3]), 2), "pickle", "numpy.matrix"),
        s("record_array.pkl", pkl(records, 4), "pickle", "record array"),
        s(
            "strings.npy",
            npy_bytes(np.array(["alpha", "beta", "gamma"])),
            "numpy",
            "unicode string array, .npy",
        ),
        s(
            "bytes_and_scalar.npz",
            npz_bytes(tags=np.array([b"a", b"bc"]), k=np.array(3.5)),
            "numpy",
            "byte strings and a 0-d array, npz",
        ),
        s(
            "float16_empty.npz",
            npz_bytes(h=np.ones((2, 2), dtype=np.float16), e=np.empty((0, 4))),
            "numpy",
            "float16 and an empty array, npz",
        ),
        s(
            "nested_objects.npz",
            npz_bytes(meta=nested),
            "numpy",
            "object array with nested containers, npz",
        ),
        s("float32_scalar.pkl", pkl(np.float32(0.25), 5), "pickle", "single float32 scalar"),
        s("sparse_csr.pkl", pkl(sparse, 4), "pickle", "scipy CSR sparse matrix"),
        s("sparse_csc.pkl", pkl(sparse.tocsc(), 2), "pickle", "scipy CSC sparse matrix"),
        s(
            "sparse_coo.joblib",
            joblib_bytes({"m": sparse.tocoo()}, 3),
            "joblib",
            "scipy COO sparse matrix, joblib",
        ),
    ]


def holdout() -> list[Sample]:
    warnings.simplefilter("ignore")
    return [*_sklearn(), *_torch(), *_numpy_scipy()]
