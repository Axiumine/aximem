# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The texts every model of the matrix is measured on, so that two fixtures say the same things.

``scripts/record_model_fixture.py`` runs these through the CPU fp32 reference of a model and
writes the answers into ``tests/fixtures/models/<slug>.json``; the matrix tests
(``tests/models``) read the fixtures and never import this file. The texts are fixed on
purpose: a model is judged on the same pairs as every other one, and a pair is never changed to
let a model pass. A pair that no model can rank is a bad pair, and is replaced for all of them
at once (then every fixture is recorded again).
"""

# (query, the passage that answers it): ten topics that share no subject, so that a model that
# reads its text must put each query's own passage first among the ten. The queries paraphrase
# their passage and mostly avoid its words.
RETRIEVAL_PAIRS: list[tuple[str, str]] = [
    (
        "when does the database backup run and how long are the copies kept?",
        (
            "The nightly backup job copies the Postgres database to object storage at 02:00 UTC "
            "and keeps the last 14 archives."
        ),
    ),
    (
        "how do I rotate the token signing key without breaking existing sessions?",
        (
            "Rotating the API signing key requires publishing the new public key to the JWKS "
            "endpoint before the old key is retired, so that tokens already issued stay valid."
        ),
    ),
    (
        "tallest mountain in Africa",
        (
            "Mount Kilimanjaro, in Tanzania, is the highest free-standing mountain in the world "
            "at 5,895 metres above sea level."
        ),
    ),
    (
        "bread recipe with a fermented starter",
        (
            "To make sourdough, mix flour, water and starter, let the dough rise overnight, then "
            "bake it in a very hot Dutch oven with the lid on for the first twenty minutes."
        ),
    ),
    (
        "why does the compiler complain about two references to one value",
        (
            "The Rust borrow checker rejects a program that holds a mutable reference while "
            "another reference to the same value is alive."
        ),
    ),
    (
        "scientist who received two Nobel prizes for work on radioactivity",
        (
            "Marie Curie won Nobel Prizes in both physics and chemistry for her research on "
            "radioactivity."
        ),
    ),
    (
        "which engineer is on call this week and when does the pager rota change",
        (
            "Our on-call rota changes every Monday at 09:00; the primary engineer carries the "
            "pager for seven days and the secondary covers nights."
        ),
    ),
    (
        "difference between restarting an unhealthy container and taking it out of traffic",
        (
            "A Kubernetes liveness probe restarts a container that stops answering, while a "
            "readiness probe only removes it from the load balancer until it recovers."
        ),
    ),
    (
        "largest coral reef in the world",
        (
            "The Great Barrier Reef off the coast of Queensland is the largest coral reef system "
            "on Earth, made of more than 2,900 individual reefs."
        ),
    ),
    (
        "why are my joins slow on big tables",
        (
            "Index the foreign key columns of a large table, because joins and cascading deletes "
            "scan the whole table without one."
        ),
    ),
]

# (query, a passage that answers it, a passage that does not): the reranker must score the
# first above the second.
RELEVANCE_PAIRS: list[tuple[str, str, str]] = [
    (
        "how do I restart a docker container",
        (
            "Run docker restart followed by the name or the id of the container to stop it and "
            "start it again."
        ),
        "The museum is open from nine to five on weekdays and closed on Mondays.",
    ),
    (
        "what is the capital of france",
        "Paris is the capital and most populous city of France.",
        "Bananas are rich in potassium and are usually harvested while they are still green.",
    ),
    (
        "python list comprehension",
        "A list comprehension builds a list from an iterable in a single expression.",
        "The annual regatta draws sailing crews from nine countries to the northern harbour.",
    ),
    (
        "how many people live in berlin",
        (
            "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 "
            "square kilometres."
        ),
        "A sonnet has fourteen lines and follows a fixed rhyme scheme.",
    ),
    (
        "which database is good for caching",
        "Redis is an in-memory data store used for caching and session storage.",
        "The orchestra tunes to the note that the oboe plays before every concert.",
    ),
    (
        "when does the nightly backup run",
        "The nightly backup job starts at 02:00 UTC and finishes within forty minutes.",
        "Glaciers move slowly downhill under their own weight and carve U-shaped valleys.",
    ),
]

# One text far beyond any window the matrix sets (more than 1,500 tokens for a BERT
# tokenizer): the vector must be that of the start of the text, which is what a model with a
# window reads.
LONG_PARAGRAPH = (
    "The ingestion service reads a batch of documents from the queue, splits each one into "
    "sections, embeds the sections and writes the vectors to the index before it acknowledges "
    "the batch. "
)
LONG_TEXT = LONG_PARAGRAPH * 60 + "THE END OF THE LONG TEXT."

# Texts for the golden vectors of an embedder, taken as stored memories (the document side) and
# as search queries.
GOLDEN_TEXTS: list[str] = [
    "x",
    "Use uv tool install for pinned global CLI tooling",
    RETRIEVAL_PAIRS[0][1],
    RETRIEVAL_PAIRS[5][1],
    "def add(a, b): return a + b  # the sum of two numbers, see tests/test_add.py::test_sum",
    (
        "Café déjà vu — naïve “quotes”, ångström and "
        "straße: 100% of 3.14159 is 3.14159."
    ),
    (
        "The release is cut from main after the gates pass. The tag is signed, the SBOM is "
        "attached to the release, and the wheel is published to the package index only after the "
        "smoke test installs it in a clean environment and starts the server."
    ),
]
