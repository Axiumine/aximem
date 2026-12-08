# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What the metrics tests share: reading a sample from a sink, and scraping and parsing a served endpoint."""
import urllib.request
from dataclasses import dataclass

from prometheus_client.parser import text_string_to_metric_families

from app.repositories.metrics.prometheus import PrometheusMetrics


def value(metrics: PrometheusMetrics, name: str, **labels: str) -> float | None:
    """One sample of the sink's registry (None when that series has no sample yet)."""
    return metrics.registry.get_sample_value(name, labels)


@dataclass(frozen=True)
class Scraped:
    """What a scrape of the endpoint returned: the text and the samples parsed from it."""

    text: str
    samples: list[tuple[str, dict[str, str], float]]

    def labels_of(self, family: str) -> list[dict[str, str]]:
        """The label sets of every sample of ``family`` (its ``_bucket``, ``_count`` and ``_sum`` samples included)."""
        return [labels for name, labels, _ in self.samples if name == family or name.startswith(f"{family}_")]


def scrape(port: int) -> Scraped:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        text = response.read().decode()
    samples = [
        (sample.name, dict(sample.labels), sample.value)
        for family in text_string_to_metric_families(text)
        for sample in family.samples
    ]
    return Scraped(text, samples)
