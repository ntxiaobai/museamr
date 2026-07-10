from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from .model import MuseAMR


MUSEAMR_PE_EMBEDDING_DIM = 960


class MuseAMRPE(MuseAMR):
    def __init__(
        self,
        *args,
        pe_dim: Optional[int] = None,
        pe_missing_strategy: str = "zeros",
        **kwargs,
    ):
        if len(args) < 2 and "d_model" not in kwargs:
            kwargs["d_model"] = MUSEAMR_PE_EMBEDDING_DIM
        super().__init__(*args, **kwargs)
        self.pe_dim = pe_dim if pe_dim is not None else self.d_model
        self.pe_missing_strategy = pe_missing_strategy
        if pe_missing_strategy != "zeros":
            raise ValueError("Only pe_missing_strategy='zeros' is currently supported.")
        if self.pe_dim == self.d_model:
            self.pe_projection: nn.Module = nn.Identity()
        else:
            self.pe_projection = nn.Linear(self.pe_dim, self.d_model)

    def _base_embedding(self, flat_table_tokens: dict[str, Any]) -> torch.Tensor:
        if "esmc_embeddings" not in flat_table_tokens:
            raise ValueError("MuseAMRPE requires flat_table_tokens['esmc_embeddings'].")
        h = self._embed_tokens(flat_table_tokens)
        pe = flat_table_tokens["esmc_embeddings"].to(h.device)
        if pe.dim() != 3:
            raise ValueError("esmc_embeddings must have shape (batch, tokens, dim).")
        if pe.shape[:2] != h.shape[:2]:
            raise ValueError(
                "esmc_embeddings must align with mutation tokens: "
                f"got {tuple(pe.shape[:2])}, expected {tuple(h.shape[:2])}."
            )
        if pe.shape[-1] != self.pe_dim:
            raise ValueError(f"Expected PE dim {self.pe_dim}, got {pe.shape[-1]}.")
        return h + self.pe_projection(pe.float())
