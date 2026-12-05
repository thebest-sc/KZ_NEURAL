
import torch
import torch.nn as nn


class KZNeural(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("Karakter sözlüğü boş olamaz!")

        self.embedding = nn.Embedding(vocab_size, 64)
        self.position = nn.Embedding(128, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.output = nn.Linear(64, vocab_size)

    def forward(self, x):
        batch_size, sequence_length = x.shape

        if sequence_length > 128:
            raise ValueError("Girdi 128 karakterden uzun olamaz!")

        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        x = self.embedding(x) + self.position(positions)

        # Gelecekteki karakterleri görmesini engelle
        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device
            ),
            diagonal=1
        ).bool()

        x = self.transformer(x, mask=mask)

        return self.output(x)
