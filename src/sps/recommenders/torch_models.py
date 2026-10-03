from __future__ import annotations

from abc import abstractmethod

import numpy as np

from sps.types import VictimFamily

try:
    import torch
    from torch.nn import functional
except ImportError as error:  # pragma: no cover
    raise ImportError("The benchmark backend requires `pip install -e '.[torch]'`.") from error


class TorchRecommender:
    family: VictimFamily

    def __init__(
        self,
        embedding_dim: int = 64,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        seed: int = 0,
        layers: int = 2,
        device: str | None = None,
        **_: object,
    ):
        self.embedding_dim, self.epochs = embedding_dim, epochs
        self.learning_rate, self.seed, self.layers = learning_rate, seed, layers
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.matrix: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None
        self._adjacency: torch.Tensor | None = None

    def fit(self, matrix: np.ndarray) -> TorchRecommender:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.matrix = np.asarray(matrix, dtype=np.float32)
        users, items = self.matrix.shape
        user_embedding = torch.nn.Embedding(users, self.embedding_dim, device=self.device)
        item_embedding = torch.nn.Embedding(items, self.embedding_dim, device=self.device)
        torch.nn.init.xavier_uniform_(user_embedding.weight)
        torch.nn.init.xavier_uniform_(item_embedding.weight)
        self._adjacency = self._normalized_adjacency(self.matrix)
        optimizer = torch.optim.Adam(
            list(user_embedding.parameters()) + list(item_embedding.parameters()),
            lr=self.learning_rate,
        )
        positive_users, positive_items = np.nonzero(self.matrix)
        batch_size = min(4096, max(1, len(positive_users)))
        for _ in range(self.epochs):
            order = rng.permutation(len(positive_users))
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                users_np, positives_np = positive_users[indices], positive_items[indices]
                negatives_np = rng.integers(0, items, len(indices))
                collision = self.matrix[users_np, negatives_np] > 0
                while collision.any():
                    negatives_np[collision] = rng.integers(0, items, collision.sum())
                    collision = self.matrix[users_np, negatives_np] > 0
                batch_users = torch.as_tensor(users_np, device=self.device)
                positives = torch.as_tensor(positives_np, device=self.device)
                negatives = torch.as_tensor(negatives_np, device=self.device)
                optimizer.zero_grad()
                all_users, all_items, auxiliary = self._representations(
                    user_embedding, item_embedding
                )
                positive_score = (all_users[batch_users] * all_items[positives]).sum(dim=1)
                negative_score = (all_users[batch_users] * all_items[negatives]).sum(dim=1)
                bpr = -functional.logsigmoid(positive_score - negative_score).mean()
                regularization = 1e-4 * (
                    user_embedding(batch_users).pow(2).mean()
                    + item_embedding(positives).pow(2).mean()
                    + item_embedding(negatives).pow(2).mean()
                )
                (bpr + regularization + auxiliary).backward()
                optimizer.step()
        with torch.no_grad():
            users_final, items_final, _ = self._representations(
                user_embedding, item_embedding, training=False
            )
        self.user_embeddings = users_final.detach().cpu().numpy()
        self.item_embeddings = items_final.detach().cpu().numpy()
        return self

    def _normalized_adjacency(self, matrix: np.ndarray) -> torch.Tensor:
        users, items = matrix.shape
        user_ids, item_ids = np.nonzero(matrix)
        left = np.r_[user_ids, item_ids + users]
        right = np.r_[item_ids + users, user_ids]
        degree = np.bincount(left, minlength=users + items).clip(min=1)
        values = 1 / np.sqrt(degree[left] * degree[right])
        indices = torch.as_tensor(np.vstack([left, right]), dtype=torch.long, device=self.device)
        values_tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        return torch.sparse_coo_tensor(indices, values_tensor, (users + items,) * 2).coalesce()

    @abstractmethod
    def _representations(self, user_embedding, item_embedding, training: bool = True): ...

    def scores(self) -> np.ndarray:
        if self.user_embeddings is None or self.item_embeddings is None:
            raise RuntimeError("fit must be called before scores")
        return self.user_embeddings @ self.item_embeddings.T

    def recommend(self, k: int = 50) -> np.ndarray:
        values = self.scores()
        assert self.matrix is not None
        values[self.matrix > 0] = -np.inf
        k = min(k, values.shape[1])
        candidates = np.argpartition(-values, k - 1, axis=1)[:, :k]
        candidate_scores = np.take_along_axis(values, candidates, axis=1)
        return np.take_along_axis(candidates, np.argsort(-candidate_scores, axis=1), axis=1)


class TorchGMF(TorchRecommender):
    family = VictimFamily.MF

    def _representations(self, user_embedding, item_embedding, training: bool = True):
        return user_embedding.weight, item_embedding.weight, torch.zeros((), device=self.device)


class TorchLightGCN(TorchRecommender):
    family = VictimFamily.GCN

    def _propagate(self, initial: torch.Tensor) -> torch.Tensor:
        assert self._adjacency is not None
        layers, current = [initial], initial
        for _ in range(self.layers):
            current = torch.sparse.mm(self._adjacency, current)
            layers.append(current)
        return torch.stack(layers).mean(dim=0)

    def _representations(self, user_embedding, item_embedding, training: bool = True):
        combined = torch.cat([user_embedding.weight, item_embedding.weight])
        propagated = self._propagate(combined)
        users = user_embedding.num_embeddings
        return propagated[:users], propagated[users:], torch.zeros((), device=self.device)


class TorchXSimGCL(TorchLightGCN):
    family = VictimFamily.GCL

    def __init__(
        self,
        *args,
        contrastive_weight: float = 0.1,
        temperature: float = 0.2,
        epsilon: float = 0.05,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.contrastive_weight, self.temperature, self.epsilon = (
            contrastive_weight,
            temperature,
            epsilon,
        )

    def _noisy_view(self, initial: torch.Tensor) -> torch.Tensor:
        assert self._adjacency is not None
        current, layers = initial, [initial]
        for _ in range(self.layers):
            current = torch.sparse.mm(self._adjacency, current)
            noise = functional.normalize(torch.rand_like(current), dim=1)
            current = current + self.epsilon * torch.sign(current) * noise
            layers.append(current)
        return torch.stack(layers).mean(dim=0)

    def _representations(self, user_embedding, item_embedding, training: bool = True):
        combined = torch.cat([user_embedding.weight, item_embedding.weight])
        clean = self._propagate(combined)
        auxiliary = torch.zeros((), device=self.device)
        if training:
            noisy = self._noisy_view(combined)
            count = min(2048, len(clean))
            indices = torch.randperm(len(clean), device=self.device)[:count]
            left = functional.normalize(clean[indices], dim=1)
            right = functional.normalize(noisy[indices], dim=1)
            logits = left @ right.T / self.temperature
            auxiliary = self.contrastive_weight * functional.cross_entropy(
                logits, torch.arange(count, device=self.device)
            )
        users = user_embedding.num_embeddings
        return clean[:users], clean[users:], auxiliary
