import pytest

from mcs_bench.paths import DEFAULT_ANNOTATIONS_DIR, DEFAULT_IMAGES_DIR, DEFAULT_SUBSETS_DIR


def require_directory(directory):
    if not directory.is_dir():
        pytest.skip(f"Local MCS-Bench data directory is missing at {directory}")
    return directory


@pytest.fixture(scope="session")
def annotations_dir():
    return require_directory(DEFAULT_ANNOTATIONS_DIR)


@pytest.fixture(scope="session")
def images_dir():
    return require_directory(DEFAULT_IMAGES_DIR)


@pytest.fixture(scope="session")
def subsets_dir():
    return require_directory(DEFAULT_SUBSETS_DIR)
