from hashlib import md5

import pytest

from scripts import prepare_byra_closure_cache as prep


def test_verify_source_rejects_unverified_file(tmp_path):
    raw = tmp_path / "datasets/raw/byra/sample.mat"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"synthetic")
    expected = md5(b"synthetic", usedforsecurity=False).hexdigest()
    (tmp_path / "datasets/expected_hashes.csv").write_text(
        f"relative_path,algorithm,expected_hash\nbyra/sample.mat,MD5,{expected}\n",
        encoding="utf-8-sig",
    )
    prep.verify_source(tmp_path, "datasets/raw/byra/sample.mat")
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="official hash"):
        prep.verify_source(tmp_path, "datasets/raw/byra/sample.mat")


@pytest.fixture
def mock_preparation(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "byra_benchmark.yaml").write_text(
        "data: {mat_path: datasets/raw/byra/sample.mat}\n", encoding="utf-8"
    )
    (configs / "byra_plan_closure.yaml").write_text("protocol_version: test\n", encoding="utf-8")
    monkeypatch.setattr(prep, "validate_config", lambda _: None)
    monkeypatch.setattr(prep, "verify_source", lambda *_: None)
    builds = []

    def prepare(_config, *, root, cache):
        assert root == tmp_path
        builds.append(cache)
        cache.mkdir()
        return None, None, None, None

    def features(family, _images, _masks, _config, *, cache):
        (cache / f"features_{family}.joblib").write_text("features", encoding="utf-8")

    monkeypatch.setattr(prep, "prepare_data", prepare)
    monkeypatch.setattr(prep, "feature_matrix", features)
    return builds


def test_promotes_only_verified_cache_and_never_trains(tmp_path, monkeypatch, mock_preparation):
    def verify(_config, family, cache):
        assert (cache / f"features_{family}.joblib").is_file()

    monkeypatch.setattr(prep, "read_cached_inputs", verify)
    cache = prep.prepare_lbp(tmp_path)
    assert cache == tmp_path / "experiments/cache/byra_sector_v1"
    assert not mock_preparation[0].exists()
    assert prep.prepare_lbp(tmp_path) == cache
    assert len(mock_preparation) == 1
    assert not (tmp_path / "experiments/results").exists()


def test_failed_verification_leaves_no_promoted_cache(tmp_path, monkeypatch, mock_preparation):
    def reject(*_):
        raise ValueError("fingerprint mismatch")

    monkeypatch.setattr(prep, "read_cached_inputs", reject)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        prep.prepare_lbp(tmp_path)
    assert not (tmp_path / "experiments/cache/byra_sector_v1").exists()
    assert not mock_preparation[0].exists()
