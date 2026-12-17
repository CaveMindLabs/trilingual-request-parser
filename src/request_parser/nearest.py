"""The training requests that look most like a given one, to help the base model as much as
an example can. Groups of one to three letters are counted, the rare ones weigh more."""

import collections
import math
import zlib

import torch

WIDTH = 8192


def grams(text: str) -> list[int]:
    text = f" {text.casefold()} "
    return [zlib.crc32(text[i : i + n].encode()) % WIDTH for n in (1, 2, 3) for i in range(len(text) - n + 1)]


class Nearest:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        counted = [collections.Counter(grams(row["request"])) for row in rows]
        seen_in = collections.Counter(gram for found in counted for gram in found)
        self.weight = {gram: math.log(len(rows) / n) + 1 for gram, n in seen_in.items()}
        self.table = torch.stack([self._vector(found) for found in counted])

    def _vector(self, found: collections.Counter) -> torch.Tensor:
        vector = torch.zeros(WIDTH)
        for gram, n in found.items():
            vector[gram] = (1 + math.log(n)) * self.weight.get(gram, 0.0)
        return vector / (vector.norm() + 1e-9)

    def to(self, request: str, count: int) -> list[dict]:
        """The closest last, next to the request."""
        likeness = self.table @ self._vector(collections.Counter(grams(request)))
        return [self.rows[i] for i in likeness.topk(count).indices.tolist()][::-1]
