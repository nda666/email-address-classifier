import random
import torch
import torch.nn as nn

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789._-"
char2idx = {c:i+1 for i,c in enumerate(CHARS)}

MAX_LEN = 32

def encode(email):
    username = email.split("@")[0].lower()

    arr = [char2idx.get(c, 0) for c in username[:MAX_LEN]]

    while len(arr) < MAX_LEN:
        arr.append(0)

    return torch.tensor(arr, dtype=torch.long)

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

# LOAD MODEL
model = EmailDetector()

model.load_state_dict(
    torch.load("email_detector.pth")
)

model.eval()

# TEST SAMPLES
samples = [
    "andi123@gmail.com",
    "rizky.pratama@yahoo.com",
    "budi_saputra99@hotmail.com",
    "sarah.connor@gmail.com",
    "kevinwijaya123@gmail.com",
    "johnsmith1998@yahoo.com",
    "putri.ayu@gmail.com",
    "davidlim77@hotmail.com",
    "michaeljordan23@gmail.com",
    "ahmadfauzi89@yahoo.com",

    "_ima8b@gmail.com",
    "_o7g3x@gmail.com",
    "_h9wf8@gmail.com",
    "_l7lon@gmail.com",
    "_l0v4g@gmail.com",
    "_x8qwe@gmail.com",
    "_r7mka@gmail.com",
    "_p2nxl@gmail.com",
    "_z8vop@gmail.com",
    "_t5wqa@gmail.com",

    "xk29qplm123@gmail.com",
    "zzq91lmx@outlook.com",
    "qpzx812mn@gmail.com",
    "a91xzzkq@yahoo.com",
    "lkqwe0912@hotmail.com",
    "mznx81qp@gmail.com",
    "xv91aaqq@outlook.com",
    "pqowieur123@yahoo.com",
    "zmxncb019@gmail.com",
    "qwplokmn88@hotmail.com",

    "andi2024@gmail.com",
    "rizky991@yahoo.com",
    "kevin12345@hotmail.com",
    "john2023@gmail.com",
    "siti890@yahoo.com",

    "qweqwe123@gmail.com",
    "xvznqpl91@yahoo.com",
    "aaazzz019@hotmail.com",
    "zxcmnb123@gmail.com",
    "ppqqww88@yahoo.com",

    "agus_setiawan@gmail.com",
    "dewi.lestari89@yahoo.com",
    "eko123@hotmail.com",
    "ferdian.pratama@gmail.com",
    "natalia_putri@yahoo.com",

    "x1z2q3w4@gmail.com",
    "qqqq1111@yahoo.com",
    "_m9xka@hotmail.com",
    "_v2qwe@gmail.com",
    "znxcmv812@yahoo.com",
]

print("=" * 80)
print(f"{'EMAIL':40} {'SCORE':10} RESULT")
print("=" * 80)

generated_count = 0
human_count = 0

with torch.no_grad():

    for email in samples:

        x = encode(email).unsqueeze(0)

        pred = model(x)

        with torch.no_grad():

            score = torch.sigmoid(pred).item()

        result = "GENERATED" if score > 0.5 else "HUMAN"

        if result == "GENERATED":
            generated_count += 1
        else:
            human_count += 1

        print(
            f"{email:40} "
            f"{score:.4f}     "
            f"{result}"
        )

print("=" * 80)
print("TOTAL")
print("GENERATED:", generated_count)
print("HUMAN     :", human_count)
print("=" * 80)