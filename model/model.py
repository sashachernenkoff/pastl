"""
PASTL: fine-tunes the Enformer trunk to predict a protein-abundance z-score from one-hot DNA.

The Enformer trunk maps [B, 196608, 4] to [B, 896, 3072] embeddings; its upper
transformer blocks and final pointwise layer are unfrozen in the second training
stage. The head reduces the 896 bins to a scalar:
  attention_head=True   spatial attention pooling, restricted by the gene-body mask
  attention_head=False  a linear layer on the central bin (Central Bin Linear)
"""

import torch
import torch.nn as nn
from enformer_pytorch import Enformer

# Compatibility with transformers versions that expect all_tied_weights_keys
if not hasattr(Enformer, 'all_tied_weights_keys'):
    Enformer.all_tied_weights_keys = property(lambda self: {})

from enformer_pytorch import from_pretrained

from config import PASTLConfig


class PASTLFinetune(nn.Module):
    def __init__(self, cfg: PASTLConfig):
        super().__init__()
        self.enformer_dim = 3072  # standard Enformer output dims
        self.attention_head = getattr(cfg, 'attention_head', False)
        
        # --- Enformer trunk ---
        self.enformer = from_pretrained(
            'EleutherAI/enformer-official-rough',
            use_tf_gamma=False
        )

        # Activation checkpointing
        if hasattr(self.enformer, 'use_checkpointing'):
            self.enformer.use_checkpointing = True

        # Freeze everything first
        for param in self.enformer.parameters():
            param.requires_grad = False
            
        if self.attention_head:
            # --- Attention head ---
            self.pointwise = nn.Sequential(
                nn.Linear(self.enformer_dim, cfg.bottleneck_dim),
                nn.ReLU(),
                nn.Dropout(cfg.bottleneck_dropout)
            )
            self.bin_weights = nn.Sequential(
                nn.Linear(cfg.bottleneck_dim, cfg.hidden_dim),
                nn.Tanh(),
                nn.Linear(cfg.hidden_dim, 1)
            )
            self.softmax = nn.Softmax(dim=1)
            self.final_dropout = nn.Dropout(cfg.head_dropout)
            self.output_head = nn.Linear(cfg.bottleneck_dim, 1)
            self._init_weights()
        else:
            # --- Central-bin linear head ---
            self.output_head = nn.Linear(self.enformer_dim, 1)

    def unfreeze_trunk(self):
        """Unfreeze the upper transformer blocks and final pointwise layer."""
        for name, param in self.enformer.named_parameters():
            if 'transformer' in name or 'final_pointwise' in name:
                param.requires_grad = True

    def _init_weights(self):
        """Initialize head weights for regression stability."""
        for m in self.pointwise:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
        for m in self.bin_weights:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
        nn.init.xavier_normal_(self.output_head.weight)
        nn.init.constant_(self.output_head.bias, 0)

    def trunk_parameters(self):
        """Returns parameters for the Enformer trunk (transformer + pointwise) that are subject to finetuning."""
        return [p for n, p in self.enformer.named_parameters() if 'transformer' in n or 'final_pointwise' in n]

    def head_parameters(self):
        """Returns parameters for the prediction head."""
        if self.attention_head:
            params = []
            for module in [self.pointwise, self.bin_weights, self.output_head, self.final_dropout]:
                params.extend([p for p in module.parameters() if p.requires_grad])
            return params
        return self.output_head.parameters()

    def forward(self, dna_seq, return_features=False, gene_mask=None, **kwargs):
        """dna_seq [B, L, 4] one-hot and gene_mask [B, 896] -> [B, 1] predicted z-scores."""
        # Enformer trunk -> embeddings [B, 896, 3072]
        _, embeddings = self.enformer(dna_seq, return_embeddings=True)

        if self.attention_head:
            embeddings = self.pointwise(embeddings)
            weights = self.bin_weights(embeddings)
            if gene_mask is not None:
                is_intergenic = (gene_mask.unsqueeze(-1) == 0.0)
                weights = weights.masked_fill(is_intergenic, -1e9)
            weights = self.softmax(weights)
            if gene_mask is not None:
                weights = weights * gene_mask.unsqueeze(-1)
                weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
            latent_feats = torch.sum(embeddings * weights, dim=1)
            prediction = self.output_head(self.final_dropout(latent_feats))
        else:
            # central bin (448 of 896)
            center_bin_idx = embeddings.shape[1] // 2
            
            latent_feats = embeddings[:, center_bin_idx, :]

            prediction = self.output_head(latent_feats)

        if return_features:
            return prediction, latent_feats

        return prediction
