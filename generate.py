import json
import random
import string
import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--count",
    type=int,
    default=100
)

parser.add_argument(
    "--format",
    choices=["json", "csv"],
    default="json"
)

parser.add_argument(
    "--label",
    type=int,
    default=1
)

args = parser.parse_args()

emails = []

domains = [
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com"
]

for i in range(args.count):

    name = ''.join(
        random.choices(
            string.ascii_lowercase +
            string.digits,
            k=random.randint(6, 12)
        )
    )

    # 40% pakai underscore depan
    if random.random() < 0.4:
        name = "_" + name

    domain = random.choice(
        domains
    )

    emails.append(
        f"{name}@{domain}"
    )

# =========================
# JSON
# =========================

if args.format == "json":

    print(json.dumps({
        "emails": emails
    }))

# =========================
# CSV
# =========================

elif args.format == "csv":

    for email in emails:

        print(
            f"{email},{args.label}"
        )