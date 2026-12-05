"""Code-level Defect Prediction Agent: AST-GAT + CodeBERT + BiLSTM (PyTorch).

Requirements (install on the experiment machine):
    pip install torch transformers javalang

Components (manuscript Section 3.2):
  * structural view : graph attention network over the method AST (javalang)
  * semantic view   : frozen CodeBERT [CLS] embedding (microsoft/codebert-base)
  * temporal view   : BiLSTM over the change history of the file
  * head            : MLP -> defect risk p_m
  * online update   : fine-tune the head on confirmed labels + replay buffer

NOTE: this module could not be executed in the authoring environment
(no PyTorch); run `python -m pytest tests/test_code_dpa.py` on your machine.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np

try:
    import javalang
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
except ImportError as e:  # pragma: no cover
    raise ImportError("code_dpa requires torch, transformers and javalang") from e

from ..types import MethodInfo

# --------------------------------------------------------------------------- AST


class NodeVocab:
    def __init__(self):
        self.idx = {"<unk>": 0}

    def get(self, name: str, grow: bool) -> int:
        if name not in self.idx and grow:
            self.idx[name] = len(self.idx)
        return self.idx.get(name, 0)


def method_ast_graph(source: str, vocab: NodeVocab, grow: bool, max_nodes: int = 400):
    """Return (node_type_ids, edge_index) of the AST of a Java method."""
    code = "class __W__ {\n" + source + "\n}"
    try:
        tree = javalang.parse.parse(code)
    except Exception:
        try:
            tree = javalang.parse.parse("class __W__ { void __m__() {\n" + source + "\n} }")
        except Exception:
            return [vocab.get("<parse_error>", grow)], []
    ids, edges, index = [], [], {}
    for path, node in tree:
        if len(ids) >= max_nodes:
            break
        index[id(node)] = len(ids)
        ids.append(vocab.get(type(node).__name__, grow))
        parent = next((p for p in reversed(path) if isinstance(p, javalang.ast.Node)), None)
        if parent is not None and id(parent) in index:
            edges.append((index[id(parent)], index[id(node)]))
    return ids, edges


class GATLayer(nn.Module):
    """Single-head graph attention layer (Velickovic et al.), dense adjacency."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a = nn.Linear(2 * d_out, 1, bias=False)

    def forward(self, h, adj):
        z = self.W(h)
        n = z.size(0)
        pair = torch.cat([z.unsqueeze(1).expand(n, n, -1), z.unsqueeze(0).expand(n, n, -1)], -1)
        e = F.leaky_relu(self.a(pair).squeeze(-1), 0.2)
        e = e.masked_fill(adj == 0, float("-inf"))
        att = torch.softmax(e, dim=-1)
        return F.elu(att @ z)


class ASTEncoder(nn.Module):
    def __init__(self, vocab_size=512, d=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.g1, self.g2 = GATLayer(d, d), GATLayer(d, d)

    def forward(self, ids, edges):
        ids = torch.tensor([i % self.emb.num_embeddings for i in ids])
        n = len(ids)
        adj = torch.eye(n)
        for u, v in edges:
            adj[u, v] = adj[v, u] = 1.0
        h = self.emb(ids)
        h = self.g2(self.g1(h, adj), adj)
        return h.mean(0)


class TemporalEncoder(nn.Module):
    def __init__(self, d_in=3, d=32):
        super().__init__()
        self.lstm = nn.LSTM(d_in, d, batch_first=True, bidirectional=True)

    def forward(self, seq):
        if not seq:
            seq = [[0.0] * self.lstm.input_size]
        x = torch.tensor(np.log1p(np.abs(np.array(seq, float))), dtype=torch.float32).unsqueeze(0)
        _, (h, _) = self.lstm(x)
        return torch.cat([h[0, 0], h[1, 0]])


class CodeBERTCache:
    def __init__(self, name="microsoft/codebert-base", device="cpu"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device
        self.cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __call__(self, key: str, source: str) -> torch.Tensor:
        if key not in self.cache:
            t = self.tok(source, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            self.cache[key] = self.model(**t).last_hidden_state[0, 0].cpu()
        return self.cache[key]


_SHARED_BERT: dict[tuple[str, str], CodeBERTCache] = {}


def shared_codebert(name="microsoft/codebert-base", device="cpu") -> CodeBERTCache:
    """One frozen CodeBERT (and embedding cache) per process: it is never trained, so all
    DPA instances can share it; this keeps memory at ~0.5 GB instead of 0.5 GB per DPA."""
    if (name, device) not in _SHARED_BERT:
        _SHARED_BERT[(name, device)] = CodeBERTCache(name, device)
    return _SHARED_BERT[(name, device)]


def _source_key(source: str) -> str:
    # embeddings are cached per method *source*: the same method id appears in many bug
    # versions with different code, so caching by id would reuse a stale embedding
    return hashlib.sha1(source.encode("utf-8", "replace")).hexdigest()


class DPANet(nn.Module):
    def __init__(self, vocab_size=512, d_ast=64, d_sem=768, d_tmp=32):
        super().__init__()
        self.ast = ASTEncoder(vocab_size, d_ast)
        self.tmp = TemporalEncoder(3, d_tmp)
        self.head = nn.Sequential(nn.Linear(d_ast + d_sem + 2 * d_tmp, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, ast_ids, ast_edges, sem, hist):
        z = torch.cat([self.ast(ast_ids, ast_edges), sem, self.tmp(hist)])
        return self.head(z).squeeze(-1)


# --------------------------------------------------------------------------- agent


class CodeDPA:
    """Same interface as OnlineMetricDPA: fit / score / update."""

    def __init__(self, online=True, epochs=5, lr=1e-3, replay=2000, seed=0, device="cpu"):
        self.online, self.epochs, self.lr, self.replay_size = online, epochs, lr, replay
        self.vocab = NodeVocab()
        self.bert = shared_codebert(device=device)
        # seed right before the trainable net is built, so its initial weights depend only on
        # `seed` (not on whether/how CodeBERT loading consumed the global RNG)
        torch.manual_seed(seed)
        random.seed(seed)
        self.net = DPANet()
        self.buffer: list[tuple[MethodInfo, int]] = []
        self.fitted = False

    def _forward(self, m: MethodInfo, grow=False):
        ids, edges = method_ast_graph(m.source, self.vocab, grow)
        return self.net(ids, edges, self.bert(_source_key(m.source), m.source), m.history)

    def _train(self, data, params, epochs):
        pos = sum(y for _, y in data)
        pw = torch.tensor((len(data) - pos) / max(1, pos))
        opt = torch.optim.Adam(params, lr=self.lr)
        self.net.train()
        for _ in range(epochs):
            random.shuffle(data)
            for m, y in data:
                logit = self._forward(m, grow=True)
                loss = F.binary_cross_entropy_with_logits(logit, torch.tensor(float(y)), pos_weight=pw)
                opt.zero_grad()
                loss.backward()
                opt.step()

    def fit(self, methods, labels):
        data = list(zip(methods, labels))
        self.buffer = data[-self.replay_size:]
        self._train(data, self.net.parameters(), self.epochs)
        self.fitted = True

    @torch.no_grad()
    def score(self, methods):
        self.net.eval()
        if not self.fitted:
            return {m.id: 0.5 for m in methods}
        return {m.id: float(torch.sigmoid(self._forward(m))) for m in methods}

    def update(self, methods, labels) -> bool:
        if not self.online or not methods:
            return False
        new = list(zip(methods, labels))
        k = min(len(self.buffer), 4 * len(new))
        data = new + random.sample(self.buffer, k)
        self._train(data, self.net.head.parameters(), epochs=2)   # head-only fine-tuning
        self.buffer = (self.buffer + new)[-self.replay_size:]
        return True
