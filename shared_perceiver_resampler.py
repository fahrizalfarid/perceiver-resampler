import torch
from perceiver_block import PerceiverBlock


class SharedPerceiverResampler(torch.nn.Module):
    def __init__(
        self,
        d_model=1024,
        num_heads=8,
        n_layers=1,
        num_latents=64,
        dropout=0.0,
    ):
        super().__init__()

        # ambil 2% nya aja, karena nilai random terlalu liar
        self.latents = torch.nn.Parameter(torch.randn(num_latents, d_model) * 0.02)
        self.hidden_states_1_type = torch.nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.hidden_states_2_type = torch.nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )

        self.blocks = torch.nn.ModuleList(
            [
                PerceiverBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = torch.nn.LayerNorm(d_model)

    def forward(self, hidden_states_1, hidden_states_2):
        batch_size = hidden_states_1.shape[0]
        latents = self.latents.unsqueeze(0).expand(batch_size, -1, -1)

        hidden_states_1 = hidden_states_1 + self.hidden_states_1_type
        hidden_states_2 = hidden_states_2 + self.hidden_states_2_type

        hidden_states = torch.cat([hidden_states_1, hidden_states_2], dim=1)

        for block in self.blocks:
            latents = block(latents, hidden_states)

        return self.final_norm(latents)


d_model = 1024
heads = 8
n_layers = 1
num_latents = 64
dropout = 0.1

model = SharedPerceiverResampler(
    d_model=d_model,
    num_heads=heads,
    n_layers=n_layers,
    num_latents=num_latents,
    dropout=dropout,
)

# seberapa banyak T tetap akan dimensinya menjadi num_latents
hidden_states_1 = torch.randn(1, 256, 1024)  # [batch_size, seq, dim]
hidden_states_2 = torch.randn(1, 1024, 1024)  # [batch_size, seq, dim]
after_resampler = model(hidden_states_1, hidden_states_2)
print(after_resampler.size())
