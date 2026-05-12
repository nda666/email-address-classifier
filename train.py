import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789._-"

char2idx = {
    c: i + 1
    for i, c in enumerate(CHARS)
}

MAX_LEN = 32

def encode(email):

    username = email.split("@")[0].lower()

    arr = [
        char2idx.get(c, 0)
        for c in username[:MAX_LEN]
    ]

    while len(arr) < MAX_LEN:
        arr.append(0)

    return torch.tensor(
        arr,
        dtype=torch.long
    )

class EmailDataset(Dataset):

    def __init__(self, csv_path):

        df = pd.read_csv(csv_path)

        self.x = df["email"].tolist()
        self.y = df["label"].tolist()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):

        return (
            encode(self.x[idx]),
            torch.tensor(
                self.y[idx],
                dtype=torch.float32
            )
        )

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

        # [BATCH, SEQ, EMB]
        # -> [BATCH, EMB, SEQ]

        x = x.permute(0, 2, 1)

        x = torch.relu(
            self.conv1(x)
        )

        x = self.pool(x)

        x = x.squeeze(-1)

        x = self.dropout(x)

        x = self.fc(x)

        return x.squeeze(1)

dataset = EmailDataset(
    "emails.csv"
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

model = EmailDetector()

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

EPOCHS = 60

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for x, y in loader:

        pred = model(x)

        loss = criterion(pred, y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        probs = torch.sigmoid(pred)

        predicted = (
            probs > 0.5
        ).float()

        correct += (
            predicted == y
        ).sum().item()

        total += y.size(0)

    accuracy = (
        correct / total
    ) * 100

    print(
        f"Epoch {epoch+1} | "
        f"Loss: {total_loss:.4f} | "
        f"Acc: {accuracy:.2f}%"
    )

torch.save(
    model.state_dict(),
    "email_detector.pth"
)

print("Model saved")