import torch
import torch.nn as nn

CHARS = (
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789._-"
)

char2idx = {
    c: i + 1
    for i, c in enumerate(CHARS)
}

MAX_LEN = 32

def encode(email: str):

    username = (
        email.split("@")[0]
        .lower()
        .strip()
    )

    arr = [
        char2idx.get(c, 0)
        for c in username[:MAX_LEN]
    ]

    while len(arr) < MAX_LEN:
        arr.append(0)

    return arr

class EmailDetector(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Embedding(
            len(char2idx) + 1,
            32
        )

        self.conv1 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        x = self.embedding(x)

        x = x.permute(0, 2, 1)

        x = torch.relu(
            self.conv1(x)
        )

        x = self.pool(x)

        x = x.squeeze(-1)

        x = self.dropout(x)

        x = self.fc(x)

        return x.squeeze(1)