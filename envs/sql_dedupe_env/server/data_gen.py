"""Seeded generator for a messy v1 shop database (duplicate customer accounts)."""

import random
import sqlite3

SCHEMA = """
CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, name TEXT, created_at TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, total_cents INTEGER NOT NULL,
                     placed_at TEXT NOT NULL);
CREATE TABLE addresses (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, line TEXT NOT NULL);
"""
FIRST = [
    "asha",
    "ravi",
    "meera",
    "kabir",
    "lena",
    "omar",
    "ivan",
    "zoe",
    "noah",
    "priya",
    "chen",
    "sara",
    "tom",
    "ana",
]
DOMAINS = ["gmail.com", "example.org", "corp.example", "mail.co"]
STREETS = ["MG Road", "Park St", "Lake View"]


def _variant(rng: random.Random, email: str) -> str:
    return rng.choice(
        [
            email,
            email.upper(),
            " " + email,
            email + " ",
            email.capitalize(),
            "\t" + email.title() + "\n",
        ]
    )


def generate(path: str, seed: int) -> None:
    """Write a fresh v1 database to ``path``; the same seed gives the same database."""
    rng = random.Random(seed)
    people = rng.randint(40, 90)
    dup_rate = rng.uniform(0.25, 0.6)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    users = []
    for p in range(people):
        base = f"{rng.choice(FIRST)}.{p}@{rng.choice(DOMAINS)}"
        copies = 1 + (rng.random() < dup_rate) + (rng.random() < dup_rate / 3)
        for _ in range(copies):
            created = (
                None
                if rng.random() < 0.15
                else (
                    f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T"
                    f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z"
                )
            )
            name = "" if rng.random() < 0.1 else base.split(".")[0].title()
            users.append((_variant(rng, base), name, created))
    users += [(None, "Guest", None)] * rng.randint(0, 3)
    rng.shuffle(users)
    db.executemany(
        "INSERT INTO users (email, name, created_at) VALUES (?, ?, ?)", users
    )
    ids = [r[0] for r in db.execute("SELECT id FROM users")]
    orders = [
        (
            rng.choice(ids),
            rng.randint(99, 250000),
            f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        )
        for _ in ids * 3
    ]
    orders += [
        (max(ids) + rng.randint(1, 50), rng.randint(99, 9999), "2026-06-01")
        for _ in range(rng.randint(0, 3))
    ]
    rng.shuffle(orders)
    db.executemany(
        "INSERT INTO orders (user_id, total_cents, placed_at) VALUES (?, ?, ?)", orders
    )
    addrs = [
        (uid, f"{rng.randint(1, 6)} {rng.choice(STREETS)}")
        for uid in ids
        for _ in range(rng.randint(0, 2))
    ]
    db.executemany("INSERT INTO addresses (user_id, line) VALUES (?, ?)", addrs)
    db.commit()
    db.close()
