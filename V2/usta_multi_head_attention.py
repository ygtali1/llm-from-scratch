import  torch
import torch.nn as nn

class UstaMultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, output_dim, context_length,
                 num_heads, dropout_rate=0.0, device="cpu"):
        super().__init__()

        self.context_length = context_length

        self.multi_head_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )

        self.projection = nn.Linear(embedding_dim, output_dim)

        mask = torch.triu(
            torch.ones(context_length, context_length),
            diagonal=1
        )

        mask = mask.masked_fill(mask == 1, float('-inf'))
        mask = mask.masked_fill(mask == 0, float(0.0))

        self.register_buffer("mask", mask)

    def forward(self, x):

        T = x.shape[1]
        attention_mask = self.mask[:T, :T]

        out, _ = self.multi_head_attention(
            x, x, x,
            attn_mask=attention_mask
        )

        out = self.projection(out)
        return out