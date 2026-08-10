from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def pytest_addoption(parser):
    parser.addoption(
        "--regen-golden",
        action="store_true",
        default=False,
        help="Rewrite the report golden files from the current renderer output.",
    )


@pytest.fixture
def regen_golden(request) -> bool:
    return request.config.getoption("--regen-golden")


@pytest.fixture
def simple_csv() -> Path:
    return FIXTURES_DIR / "simple.csv"


@pytest.fixture
def ambiguous_id_csv() -> Path:
    return FIXTURES_DIR / "ambiguous_id.csv"


@pytest.fixture
def tiny_csv() -> Path:
    return FIXTURES_DIR / "tiny_dataset.csv"
