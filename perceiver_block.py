import torch


class PerceiverBlock(torch.nn.Module):
    def __init__(self, d_model=1024, num_heads=8, dropout=0.0):
        super().__init__()

        self.norm_latent_cross = torch.nn.LayerNorm(d_model)
        self.norm_hidden_states = torch.nn.LayerNorm(d_model)
        self.cross_attention = torch.nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # self attention
        self.norm_latents = torch.nn.LayerNorm(d_model)
        self.self_attention = torch.nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # feed-forward-networks
        self.norm_ffn = torch.nn.LayerNorm(d_model)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(in_features=d_model, out_features=d_model * 4),
            torch.nn.GELU(),
            torch.nn.Linear(in_features=d_model * 4, out_features=d_model),
            torch.nn.Dropout(dropout),
        )

    def forward(self, latents, hidden_states):
        q = self.norm_latent_cross(latents)
        kv = self.norm_hidden_states(hidden_states)
        attn_out, _ = self.cross_attention(
            query=q, key=kv, value=kv, need_weights=False
        )
        latents = latents + attn_out

        # self attention antar latent
        x = self.norm_latents(latents)
        attn_out, _ = self.self_attention(x, x, x, need_weights=False)
        latents = latents + attn_out

        # ffn
        latents = latents + self.ffn(latents)
        return self.norm_ffn(latents)
