import json
import random
import argparse

from faker import Faker

fake = Faker("id_ID")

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
    default=0
)

args = parser.parse_args()

domains = [
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "hotmail.com"
]

emails = []

def clean_text(text):

    return (
        text.lower()
        .replace(" ", "")
        .replace("'", "")
    )

for i in range(args.count):

    first = clean_text(
        fake.first_name()
    )

    last = clean_text(
        fake.last_name()
    )

    pattern = random.choice([
        f"{first}.{last}",
        f"{first}{last}",
        f"{first}_{last}",
        f"{first}.{last}{random.randint(1980, 2010)}",
        f"{first}{random.randint(1, 9999)}",
        f"{first}.{random.randint(1,999)}",
        f"{first}{last}{random.randint(80,99)}",
    ])

    domain = random.choice(
        domains
    )

    email = f"{pattern}@{domain}"

    emails.append(email)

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