from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
import yaml

from nafld_benchmark.calibration import IMAGE_MEAN, SCORE_MEAN, PatientCalibrator, patient_scores
from nafld_benchmark.classical import make_estimator
from nafld_benchmark.closure import DEEP_CANDIDATES, run_classical_closure, run_deep_closure, validate_inputs
from nafld_benchmark.measurement import ResourceMeasurement
from nafld_benchmark.splits import make_outer_splits
from nafld_benchmark.tracking import array_sha256, file_sha256
from scripts.run_plan_closure import main, require_committed_code, validate_config, write_tables


def synthetic_data(n=20):
    rows, values = [], []
    for patient in range(n):
        label = patient % 2
        for image in range(2):
            rows.append({"sample_id": f"p{patient}-i{image}", "patient_id": f"p{patient}", "label": label})
            values.append([label * 2 + image * 0.1 + patient * 0.001, 7.0, np.nan])
    metadata = pd.DataFrame(rows)
    splits = make_outer_splits(metadata, n_splits=2, seed=7)
    return np.asarray(values), metadata, splits


def score_frame():
    _, metadata, _ = synthetic_data(8)
    metadata["raw_score"] = np.where(metadata.label == 1, 2.0, -2.0) + np.tile([-0.5, 0.5], 8)
    return metadata


def test_new_selector_is_train_only_and_legacy_estimator_is_unchanged():
    original = make_estimator("svm_rbf", {"C": 1, "gamma": "scale"}, 3)
    assert list(original.named_steps) == ["scale", "model"]
    estimator = make_estimator("svm_rbf", {"C": 1, "gamma": "scale"}, 3, select_features=True)
    training = np.array([[0, 7, np.nan], [1, 7, np.nan], [2, 7, np.nan], [3, 7, np.nan]])
    estimator.fit(training, [0, 0, 1, 1])
    assert estimator.named_steps["select"].get_support().tolist() == [True, False, False]
    assert estimator.named_steps["scale"].mean_.tolist() == [1.5]
    first = estimator.decision_function([[4, 7, np.nan]])
    second = estimator.decision_function([[4, 999, -999]])
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(estimator.named_steps["impute"].statistics_, [1.5, 7, 0])
    with pytest.raises(ValueError):
        estimator.predict([[np.inf, 0, 0]])


def test_calibration_image_mean_is_reconstructible_and_patient_weighted():
    internal = score_frame()
    internal = internal.drop(index=1).reset_index(drop=True)
    fitted = PatientCalibrator().fit(internal)
    assert fitted.diagnostics["n_patients"] == 8
    assert fitted.diagnostics["sample_weight_sum"] == pytest.approx(8)
    assert fitted.diagnostics["n_negative_patients"] == 4
    assert fitted.diagnostics["n_positive_patients"] == 4
    external = score_frame().assign(patient_id=lambda x: "test-" + x.patient_id,
                                    sample_id=lambda x: "test-" + x.sample_id)
    images, patients = fitted.predict(external)
    expected = images.groupby("patient_id").probability.mean().sort_index()
    np.testing.assert_allclose(expected, patients.set_index("patient_id").probability.sort_index())
    old_threshold = fitted.threshold
    flipped = external.assign(label=1 - external.label)
    np.testing.assert_allclose(fitted.predict(flipped)[0].probability, images.probability)
    assert fitted.threshold == old_threshold


def test_legacy_and_new_aggregation_are_not_conflated():
    internal = score_frame()
    external = internal.copy()
    external.loc[:1, "raw_score"] = [-10, 2]
    image_mean = PatientCalibrator(aggregation=IMAGE_MEAN).fit(internal)
    score_mean = PatientCalibrator(aggregation=SCORE_MEAN).fit(internal)
    _, new = image_mean.predict(external)
    _, old = score_mean.predict(external)
    assert not np.allclose(new.probability, old.probability)
    np.testing.assert_allclose(old.probability, score_mean.model.predict_proba(
        patient_scores(external)[["raw_score"]].to_numpy())[:, 1])
    assert set(new.aggregation) == {IMAGE_MEAN}
    assert set(old.aggregation) == {SCORE_MEAN}


def test_isotonic_clip_and_degenerate_status_are_explicit():
    fitted = PatientCalibrator(method="isotonic").fit(score_frame())
    assert fitted.diagnostics["exploratory"]
    assert fitted.diagnostics["n_steps"] == len(np.unique(fitted.model.y_thresholds_))
    assert fitted.diagnostics["n_thresholds"] == len(fitted.model.X_thresholds_)
    images, _ = fitted.predict(score_frame().assign(raw_score=np.tile([-100, 100], 8)))
    assert images.probability.between(0, 1).all()
    degenerate = PatientCalibrator(method="isotonic").fit(score_frame().assign(raw_score=0))
    assert degenerate.diagnostics["status"] == "degenerate"
    with pytest.raises(RuntimeError, match="not evaluable"):
        degenerate.predict(score_frame())
    inverse = score_frame().assign(raw_score=lambda x: -x.raw_score)
    assert PatientCalibrator(method="isotonic").fit(inverse).diagnostics["status"] == "degenerate"


@pytest.mark.parametrize("failure", ["duplicate", "missing", "nonfinite", "labels", "folds"])
def test_calibrator_rejects_invalid_image_records(failure):
    frame = score_frame()
    if failure == "duplicate":
        frame.loc[1, "sample_id"] = frame.loc[0, "sample_id"]
    elif failure == "missing":
        frame.loc[0, "patient_id"] = None
    elif failure == "nonfinite":
        frame.loc[0, "raw_score"] = np.inf
    elif failure == "labels":
        frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    else:
        frame["outer_fold"] = np.tile([0, 1], 8)
    with pytest.raises(ValueError):
        PatientCalibrator().fit(frame)


def test_classical_closure_no_outer_leakage_and_complete_artifacts(monkeypatch, tmp_path):
    import nafld_benchmark.closure as module

    values, metadata, splits = synthetic_data()
    original_fit = module._fit
    original_calibrate = PatientCalibrator.fit
    current, snapshots = {}, []

    def step(fields):
        current.update(fields)

    def guarded_fit(estimator, features, training):
        heldout = set(splits.loc[splits.outer_fold == current["outer_fold"], "patient_id"])
        assert not heldout.intersection(training.patient_id)
        return original_fit(estimator, features, training)

    def guarded_calibrate(self, internal):
        heldout = set(splits.loc[splits.outer_fold == current["outer_fold"], "patient_id"])
        assert not heldout.intersection(internal.patient_id)
        return original_calibrate(self, internal)

    monkeypatch.setattr(module, "_fit", guarded_fit)
    monkeypatch.setattr(PatientCalibrator, "fit", guarded_calibrate)
    result = run_classical_closure(values, metadata, splits, "svm_rbf", seed=7, inner_folds=2,
        candidates=[{"C": 0.1, "gamma": "scale"}, {"C": 1, "gamma": "scale"}],
        on_step=step, on_fold=lambda outer, tables: snapshots.append((outer, len(tables["predictions_patient"]))))
    tables = result.tables()
    assert len(tables["predictions_image"]) == 40
    assert len(tables["predictions_patient"]) == 20
    assert tables["tuning"].selected.sum() == 2
    assert set(tables["feature_selection"].selected_columns) == {1}
    assert len(snapshots) == 2 and snapshots[-1][1] == 20
    assert set(tables["internal_predictions_image"].stage) == {"selection", "calibration"}
    for outer, frame in tables["internal_predictions_image"].groupby("outer_fold"):
        assert not set(frame.patient_id) & set(splits.loc[splits.outer_fold == outer, "patient_id"])
    write_tables(tables, tmp_path)
    assert pd.read_csv(tmp_path / "predictions_image.csv").shape[0] == 40
    assert (tmp_path / "calibration_diagnostics.csv").exists()
    assert (tmp_path / "costs.csv").exists()


def test_closure_rejects_split_and_label_mismatches_before_fitting():
    values, metadata, splits = synthetic_data()
    with pytest.raises(ValueError, match="exactly"):
        validate_inputs(values, metadata, splits.iloc[:-1])
    wrong = splits.copy()
    wrong.loc[0, "label"] = 1 - wrong.loc[0, "label"]
    with pytest.raises(ValueError, match="exactly"):
        validate_inputs(values, metadata, wrong)


def test_deep_grid_uses_paired_seeds_and_no_external_training(monkeypatch):
    import nafld_benchmark.closure as module

    _, metadata, splits = synthetic_data()
    images = np.asarray([np.full((8, 8), 40 + 170 * label, dtype=np.uint8) for label in metadata.label])
    calls, current = [], {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def fake_train(architecture, images, development, training, validation, *args, **kwargs):
        heldout = set(splits.loc[splits.outer_fold == current["outer_fold"], "patient_id"])
        assert not heldout & set(development.patient_id)
        if validation is not None:
            assert not set(development.iloc[training].patient_id) & set(development.iloc[validation].patient_id)
        calls.append({**current, "training_seed": args[-1], **kwargs})
        return SimpleNamespace(model=object(), best_epoch=0,
                               history=pd.DataFrame([{"epoch": 0, "learning_rate": kwargs["head_lr"]}]))

    def fake_logits(model, loader):
        selected = loader.dataset.indices
        frame = loader.dataset.metadata.iloc[selected][["sample_id", "patient_id", "label"]].copy()
        frame["logit"] = loader.dataset.images[selected].mean(axis=(1, 2)) / 255 - 0.5
        return frame

    monkeypatch.setattr(module, "train_model", fake_train)
    monkeypatch.setattr(module, "predict_logits", fake_logits)
    result = run_deep_closure(images, metadata, splits, "resnet18", seed=7, inner_folds=2,
        candidates=DEEP_CANDIDATES, on_step=lambda fields: current.update(fields))
    tables = result.tables()
    assert len(calls) == 2 * (4 * 2 + 1)
    assert len(tables["predictions_patient"]) == 20
    assert len(tables["predictions_image"]) == 40
    assert set(tables["tuning"].query("selected").candidate) == {0}
    assert all(call["fixed_epochs"] == 3 for call in calls if "fixed_epochs" in call)
    for outer in [0, 1]:
        for inner in [0, 1]:
            selected = [c for c in calls if c["outer_fold"] == outer and c.get("inner_fold") == inner
                        and "fixed_epochs" not in c]
            assert len({c["training_seed"] for c in selected}) == 1


def test_actual_optimizer_receives_grid_values_on_tiny_synthetic_network(monkeypatch):
    import nafld_benchmark.deep as module

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 1)
            self.layer4 = nn.Identity()

        def forward(self, value):
            return self.fc(value.mean(dim=(2, 3)))

    monkeypatch.setattr(module, "create_model", lambda architecture: Tiny())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, metadata, _ = synthetic_data(6)
    images = np.stack([np.full((8, 8), 40 + 170 * label, dtype=np.uint8) for label in metadata.label])
    trained = module.train_model("resnet18", images, metadata, np.arange(8), np.arange(8, 12),
        batch_size=4, head_epochs=1, finetune_epochs=1, patience=3, seed=7,
        head_lr=0.0003, finetune_lr=0.00003, weight_decay=0.001)
    assert trained.history.phase.tolist() == ["head", "finetune"]
    assert trained.history.learning_rate.tolist() == [0.0003, 0.00003]
    assert trained.history.weight_decay.tolist() == [0.001, 0.001]
    with pytest.raises(ValueError, match="patient"):
        module.train_model("resnet18", images, metadata, np.array([0, 2]), np.array([1, 3]),
                           4, 1, 1, 3, 7)


def test_dry_run_never_opens_data_or_starts_training(monkeypatch, capsys):
    import scripts.run_plan_closure as runner

    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run touched data or training")

    monkeypatch.setattr(runner, "read_cached_inputs", forbidden)
    monkeypatch.setattr(runner, "run_deep_closure", forbidden)
    main(["--architecture", "resnet18", "--dry-run"])
    assert '"training_started": false' in capsys.readouterr().out


def test_runner_requires_commit_and_explicit_resource_budget(monkeypatch):
    monkeypatch.setattr("scripts.run_plan_closure.subprocess.check_output", lambda *args, **kwargs: " M src/file.py")
    with pytest.raises(RuntimeError, match="Commit"):
        require_committed_code(Path.cwd())
    with pytest.raises(SystemExit):
        main(["--architecture", "resnet18", "--execute"])
    with pytest.raises(SystemExit):
        main(["--architecture", "efficientnet_b0", "--stability-seed", "20260620"])


def test_config_version_and_primary_policy_are_guarded():
    config = yaml.safe_load(Path("configs/byra_plan_closure.yaml").read_text())
    validate_config(config)
    bad = deepcopy(config)
    bad["calibration"]["primary"] = "isotonic"
    with pytest.raises(ValueError, match="policy"):
        validate_config(bad)
    bad = deepcopy(config)
    bad["deep_models"]["candidates"][0]["head_lr"] = 0.05
    with pytest.raises(ValueError, match="grid"):
        validate_config(bad)
    assert len(config["deep_models"]["candidates"]) == 4


def test_array_hash_checks_content_shape_and_type():
    values = np.arange(4, dtype=np.uint8)
    assert array_sha256(values) != array_sha256(values.reshape(2, 2))
    assert array_sha256(values) != array_sha256(values.astype(np.float32))
    assert array_sha256(values) == array_sha256(values.copy())


def test_resource_monitor_stops_on_exception():
    measured = ResourceMeasurement()
    with pytest.raises(RuntimeError):
        with measured:
            raise RuntimeError("synthetic failure")
    assert measured.result["status"] == "failed"
    assert measured.result["rss_samples"] >= 2
    assert not measured._thread.is_alive()


@pytest.fixture
def synthetic_runner(monkeypatch, tmp_path):
    import scripts.run_plan_closure as runner

    config = yaml.safe_load(Path("configs/byra_plan_closure.yaml").read_text())
    config["uncertainty"]["bootstrap_replicates"] = 12
    for directory in ["configs", "scripts", "experiments"]:
        (tmp_path / directory).mkdir()
    (tmp_path / "configs/byra_plan_closure.yaml").write_text(yaml.safe_dump(config))
    for name in ["scripts/run_plan_closure.py", "requirements-lock.txt", "requirements-benchmark.txt"]:
        (tmp_path / name).write_text("synthetic fixture\n")
    columns = pd.read_csv("experiments/registry.csv", nrows=0).columns
    pd.DataFrame(columns=columns).to_csv(tmp_path / "experiments/registry.csv", index=False)
    (tmp_path / "experiments/EXPERIMENT_LOG.md").write_text("# Synthetic tests\n")
    features, metadata, splits = synthetic_data()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_committed_code", lambda root: None)
    monkeypatch.setattr(runner, "environment_snapshot", lambda root: {"synthetic_test": True, "git_commit": "a" * 40})
    monkeypatch.setattr(runner, "git_revision", lambda root: ("a" * 40, ""))
    monkeypatch.setattr(runner, "read_cached_inputs", lambda config, feature, cache=None: (
        None, features, ["signal", "constant", "missing"], metadata, splits))

    def synthetic_engine(values, metadata, splits, family, **kwargs):
        kwargs["inner_folds"] = 2
        return run_classical_closure(values, metadata, splits, family,
                                     candidates=[{"C": 1, "gamma": "scale"}], **kwargs)

    monkeypatch.setattr(runner, "run_classical_closure", synthetic_engine)
    arguments = ["--model", "svm_rbf", "--feature", "lbp", "--execute",
                 "--experiment-id", "EXP-20500101-001", "--max-seconds", "120", "--max-cache-mib", "10"]
    return runner, tmp_path, arguments


def test_runner_synthetic_completion_and_no_overwrite(synthetic_runner):
    runner, root, arguments = synthetic_runner
    runner.main(arguments)
    output = root / "experiments/results/EXP-20500101-001"
    assert json.loads((output / "run_state.json").read_text())["state"] == "completed"
    assert not (root / "experiments/work/EXP-20500101-001").exists()
    registry = pd.read_csv(root / "experiments/registry.csv")
    assert registry.shape[0] == 1 and registry.status.iloc[0] == "completed"
    assert pd.read_csv(output / "predictions_image.csv").shape[0] == 40
    assert pd.read_csv(output / "predictions_patient.csv").shape[0] == 20
    assert pd.read_csv(output / "inference_cost.csv").shape[0] == 4
    checkpoints = pd.read_csv(output / "checkpoints.csv")
    assert len(checkpoints) == 2
    for row in checkpoints.itertuples():
        assert file_sha256(root / row.checkpoint) == row.checkpoint_sha256
        assert file_sha256(root / row.calibrators_path) == row.calibrators_sha256
    hashes = json.loads((output / "artifact_hashes.json").read_text())
    assert "summary.md" in hashes and "source_hashes.json" in hashes
    assert any(name.startswith("figures/") for name in hashes)
    assert all(file_sha256(output / name) == digest for name, digest in hashes.items())
    assert "EXP-20500101-001" in (root / "experiments/EXPERIMENT_LOG.md").read_text()
    with pytest.raises(ValueError, match="registered"):
        runner.main(arguments)
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 1


def test_runner_checkpoint_failure_keeps_predictions_without_registry(synthetic_runner, monkeypatch):
    runner, root, arguments = synthetic_runner

    def failed_dump(*args, **kwargs):
        raise OSError("Synthetic checkpoint failure")

    monkeypatch.setattr(runner.joblib, "dump", failed_dump)
    with pytest.raises(OSError, match="checkpoint"):
        runner.main(arguments)
    work = root / "experiments/work/EXP-20500101-001"
    assert json.loads((work / "run_state.json").read_text())["state"] == "incomplete"
    assert (work / "predictions_image.csv").exists()
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 0
    assert not (root / "experiments/results/EXP-20500101-001").exists()
    with pytest.raises(FileExistsError):
        runner.main(arguments)


def test_runner_registry_failure_is_not_reported_completed(synthetic_runner, monkeypatch):
    runner, root, arguments = synthetic_runner

    def failed_registration(*args, **kwargs):
        raise OSError("Synthetic registry failure")

    monkeypatch.setattr(runner, "append_registry", failed_registration)
    with pytest.raises(OSError, match="registry"):
        runner.main(arguments)
    output = root / "experiments/results/EXP-20500101-001"
    assert json.loads((output / "run_state.json").read_text())["state"] == "registration_incomplete"
    assert (output / "metrics.json").exists()
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 0


def test_runner_profiling_failure_keeps_checkpoint_hashes(synthetic_runner, monkeypatch):
    runner, root, arguments = synthetic_runner

    def failed_profile(*args, **kwargs):
        raise RuntimeError("Synthetic profiling failure")

    monkeypatch.setattr(runner, "_profile", failed_profile)
    with pytest.raises(RuntimeError, match="profiling"):
        runner.main(arguments)
    work = root / "experiments/work/EXP-20500101-001"
    assert json.loads((work / "run_state.json").read_text())["state"] == "incomplete"
    checkpoint = pd.read_csv(work / "checkpoints.csv").iloc[0]
    assert file_sha256(root / checkpoint.checkpoint) == checkpoint.checkpoint_sha256
    assert (work / "predictions_patient.csv").exists()
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 0


def test_runner_rejects_a_changed_code_revision_before_registration(synthetic_runner, monkeypatch):
    runner, root, arguments = synthetic_runner
    monkeypatch.setattr(runner, "git_revision", lambda root: ("b" * 40, ""))
    with pytest.raises(RuntimeError, match="changed"):
        runner.main(arguments)
    work = root / "experiments/work/EXP-20500101-001"
    assert json.loads((work / "run_state.json").read_text())["state"] == "incomplete"
    assert (work / "metrics.json").exists()
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 0


def test_pretraining_encoders_are_hashed_and_resnet_only(tmp_path):
    from scripts.run_plan_closure import load_encoder

    config = yaml.safe_load(Path("configs/byra_plan_pretraining.yaml").read_text(encoding="utf-8"))
    assert len(config["encoders"]) == 7
    for name in config["encoders"]:
        entry = load_encoder(name)
        assert entry["checkpoint"].startswith("experiments/cache/hepatic_pretraining/")
        assert len(entry["sha256"]) == 64
    with pytest.raises(ValueError, match="Unknown"):
        load_encoder("imagenet")
    bad = deepcopy(config)
    bad["encoders"]["lus_ssl"]["sha256"] = "abc"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_encoder("lus_ssl", path)
    with pytest.raises(SystemExit):
        main(["--architecture", "mobilenet_v3_small", "--encoder", "lus_ssl"])


def test_pretraining_runner_rejects_a_changed_checkpoint(synthetic_runner, monkeypatch):
    runner, root, _ = synthetic_runner
    (root / "configs/byra_plan_pretraining.yaml").write_text(
        Path("configs/byra_plan_pretraining.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    checkpoint = root / "experiments/cache/hepatic_pretraining/resnet18_lus_ssl_encoder.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"not the registered encoder")
    with pytest.raises(ValueError, match="hash mismatch"):
        runner.main(["--architecture", "resnet18", "--encoder", "lus_ssl", "--execute",
                     "--experiment-id", "EXP-20500101-002", "--max-seconds", "60", "--max-cache-mib", "10"])
    assert not (root / "experiments/work/EXP-20500101-002").exists()
    assert len(pd.read_csv(root / "experiments/registry.csv")) == 0
