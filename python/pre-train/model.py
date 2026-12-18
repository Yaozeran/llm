from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50_257
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = True


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=config.n_embd,
                nhead=config.n_head,
                dim_feedforward=4 * config.n_embd,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                bias=config.bias,
            )
            for _ in range(config.n_layer)
        )
        self.norm = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.lm_head.weight = self.token_embedding.weight

    @classmethod
    def from_pretrained(cls, checkpoint_path: str | Path) -> "GPT":
        """Load a local train.py checkpoint for inference on CPU."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = cls(GPTConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        return model.eval()

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score next tokens and optionally compute loss against shifted targets."""
        _, length = idx.shape
        if not 0 < length <= self.config.block_size:
            raise ValueError(f"sequence length must be between 1 and {self.config.block_size}")
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as input token IDs")

        positions = torch.arange(length, device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(positions))

        # In TransformerEncoderLayer, True entries block attention.
        causal_mask = torch.ones((length, length), dtype=torch.bool, device=idx.device).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=causal_mask, is_causal=True)
        x = self.norm(x)

        if targets is None:
            return self.lm_head(x[:, -1:, :]), None

        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Append tokens sampled from the model's next-token distribution."""
        for _ in range(max_new_tokens):
            context = idx[:, -self.config.block_size:]
            logits, _ = self(context)
            scores = logits[:, -1, :] / temperature
            if top_k is not None:
                top_scores, _ = scores.topk(min(top_k, scores.size(-1)))
                scores = scores.masked_fill(scores < top_scores[:, -1:], float("-inf"))
            next_token = torch.multinomial(scores.softmax(dim=-1), num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


