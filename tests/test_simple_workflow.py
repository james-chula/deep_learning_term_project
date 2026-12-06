import ast
import json
from pathlib import Path
import unittest
import sys
import types
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class SimpleWorkflowStaticTests(unittest.TestCase):
    def read(self, name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_active_files_compile(self):
        for name in [
            "config.py", "data.py", "demo.py", "model.py", "train.py",
            "run_experiment.py", "src/bloodmnist_baselines/data.py",
        ]:
            ast.parse(self.read(name), filename=name)

    def test_three_modes_and_locked_test_policy(self):
        config = self.read("config.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        provider = self.read("src/bloodmnist_baselines/data.py")
        self.assertIn("majority", config)
        self.assertIn("linear_probe", config)
        self.assertIn("finetune", config)
        self.assertIn("scratch", config)
        self.assertIn('\\"test_evaluated\\": False', notebook)
        self.assertIn('"test_policy": "locked_not_loaded"', provider)
        self.assertIn('split="test"', provider)
        self.assertIn("def build_final_test_dataset", provider)
        self.assertNotIn("include_test", provider)
        ordinary_provider = provider.split("def build_final_test_dataset", 1)[0]
        self.assertNotIn('split="test"', ordinary_provider)

    def test_scratch_and_augmentation_controls_are_explicit(self):
        config = self.read("config.py")
        model = self.read("model.py")
        data = self.read("data.py")
        runner = self.read("run_experiment.py")
        self.assertIn('"augmentation_policy": "none"', config)
        self.assertIn('None if mode == "scratch"', model)
        self.assertIn('transforms.RandomVerticalFlip()', data)
        self.assertIn('transforms.RandomRotation(15)', data)
        self.assertIn('"random_weights_none"', runner)

    def test_controlled_run_metadata_is_recorded(self):
        config = self.read("config.py")
        runner = self.read("run_experiment.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        for field in ["condition_id", "experiment_stage", "seed_role", "augmentation_policy"]:
            self.assertIn(field, config)
            self.assertIn(field, runner)
            self.assertIn(field, notebook)
        self.assertIn("experiment_context(CONFIG)", notebook)

    def test_fixed_subset_cannot_fallback(self):
        source = self.read("data.py")
        self.assertIn("Fixed 1% mode requires", source)
        self.assertIn("Fixed subset manifest not found", self.read("src/bloodmnist_baselines/data.py"))

    def test_subset_path_comes_from_audit_manifest(self):
        config = self.read("config.py")
        source = self.read("data.py")
        self.assertNotIn(chr(34) + "subset_manifest_path" + chr(34) + ":", config)
        self.assertIn("audit.get(\"subset_manifest\")", source)
        self.assertIn("override differs from the audited subset manifest", source)

    def test_provider_creates_data_root_before_dataset_setup(self):
        source = self.read("src/bloodmnist_baselines/data.py")
        mkdir = source.index("root.mkdir(parents=True, exist_ok=True)")
        train = source.index("BloodMNIST(split=\"train\"")
        self.assertLess(mkdir, train)

    def test_linear_probe_keeps_frozen_backbone_in_eval_mode(self):
        training = self.read("train.py")
        runner = self.read("run_experiment.py")
        self.assertIn("model.eval()", training)
        self.assertIn("model.fc.train()", training)
        self.assertIn('freeze_backbone=(mode == "linear_probe")', runner)

    def test_neural_selection_is_validation_macro_f1(self):
        source = self.read("run_experiment.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        self.assertIn('if validation_result["macro_f1"] > best_f1:', source)
        self.assertIn('"best_model.pt"', source)
        self.assertIn('\\"metrics.json\\"', notebook)
        self.assertIn('"learning_curves.png"', source)

    def test_notebook_composes_shared_workflow_apis(self):
        notebook = json.loads((ROOT / "notebooks/colab_run.ipynb").read_text(encoding="utf-8"))
        text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("Using latest cloned commit:", text)
        self.assertNotIn("COMMIT =", text)
        self.assertNotIn("git checkout --detach", text)
        self.assertNotIn("assert current_commit() ==", text)
        self.assertIn("notebook is the sole execution interface", text)
        runner = self.read("run_experiment.py")
        self.assertNotIn("def main(", runner)
        self.assertNotIn('if __name__ == "__main__":', runner)
        self.assertNotIn("DataLoader(", text)
        self.assertNotIn("resnet18(", text)
        for stage in [
            "Runtime and source provenance", "Batch configuration",
            "Reusable notebook orchestration", "One-run function",
            "Execute the batch", "Batch status and download",
        ]:
            self.assertIn(stage, text)
        for shared_api in [
            "get_data_loaders", "create_model", "train_neural_mode",
            "evaluate_best_checkpoint", "save_validation_diagnostics", "create_artifact_zip",
        ]:
            self.assertIn(shared_api, text)
        self.assertIn("RUN_CONFIGS_STAGE_A", text)
        self.assertIn("RUN_CONFIGS_STAGE_B", text)
        self.assertIn("RUN_CONFIGS_STAGE_C_SELECTION", text)
        self.assertIn("RUN_CONFIGS_STAGE_C_CONFIRMATION", text)
        self.assertIn('STAGE_C_STRATEGY = "finetune"', text)
        self.assertIn('STAGE_C_SCALE = "100pct"', text)
        self.assertIn("STAGE_C_SELECTED_LR = 0.001", text)
        self.assertIn('ACTIVE_STAGE = "validation_complete_no_active_runs"', text)
        self.assertIn("ACTIVE_RUN_CONFIGS = []", text)
        self.assertIn("validate_run_configs(ACTIVE_RUN_CONFIGS)", text)
        self.assertIn("assert len(RUN_CONFIGS_STAGE_C_SELECTION) == 3", text)
        self.assertIn("assert len(RUN_CONFIGS_STAGE_C_CONFIRMATION) == 2", text)
        self.assertIn('"experiment_stage": "augmentation_selection"', text)
        self.assertIn('"experiment_stage": "augmentation_confirmation"', text)
        self.assertIn('"augmentation_policy": "proposal"', text)
        self.assertIn("CONFIRMATION_SEEDS = [42, 123]", text)
        self.assertIn('("linear_probe", "1pct"): 0.01', text)
        self.assertIn('("linear_probe", "100pct"): 0.01', text)
        self.assertIn('("finetune", "1pct"): 0.001', text)
        self.assertIn('("finetune", "100pct"): 0.0001', text)
        self.assertIn('("scratch", "1pct"): 0.001', text)
        self.assertIn('("scratch", "100pct"): 0.0001', text)
        self.assertIn("assert len(RUN_CONFIGS_STAGE_B) == 12", text)
        self.assertIn("validate_run_configs", text)
        self.assertIn('"scratch"', text)
        self.assertIn("allowed_augmentation", text)
        self.assertIn('"scratch": [0.0001, 0.001, 0.01]', text)
        self.assertIn('DATA_SCALES = [("1pct", True), ("100pct", False)]', text)
        self.assertIn('print(f"Active stage: {ACTIVE_STAGE}; planned runs: {len(run_plan)}")', text)
        self.assertIn('f"{stamp}_{ACTIVE_STAGE}_batch_manifest"', text)
        self.assertIn("pd.DataFrame(run_plan)", text)
        self.assertIn("def run_one(", text)
        self.assertIn("FAILED [{run_id}]", text)
        self.assertIn("Failed run IDs:", text)
        self.assertIn("No active training runs. Skipping empty batch packaging.", text)
        self.assertIn('"run_id": run_id', text)
        self.assertIn('provider_metadata["test_policy"] == "locked_not_loaded"', text)
        self.assertIn("Reset after preview iteration/model creation for reproducible training", text)

    def test_selected_checkpoint_diagnostics_and_archive_are_shared(self):
        source = self.read("run_experiment.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        self.assertIn("def evaluate_best_checkpoint", source)
        self.assertIn('checkpoint_path = Path(output_folder) / "best_model.pt"', source)
        self.assertIn("def save_validation_diagnostics", source)
        self.assertIn("def save_validation_outputs", source)
        self.assertIn('"validation_outputs.npz"', source)
        self.assertIn('"validation_outputs_manifest.json"', source)
        for field in [
            "sample_positions", "labels", "predictions", "probabilities",
            "canonical_class_names", "display_class_names",
        ]:
            self.assertIn(f'"{field}"', source)
        module = ast.parse(source)
        save_outputs = next(
            node for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "save_validation_outputs"
        )
        save_outputs_source = ast.get_source_segment(source, save_outputs)
        if save_outputs_source is None:
            self.fail("Could not recover save_validation_outputs source.")
        for derived_field in [
            '"mistake_positions":', '"logits":', '"per_example_losses":',
            '"confidence":', '"prediction_margin":', '"predictive_entropy":',
            '"confusion_counts":', '"class_support":', '"class_prevalence":',
        ]:
            self.assertNotIn(derived_field, save_outputs_source)
        self.assertIn("save source arrays only", source)
        self.assertIn("save_validation_outputs(selected_result", notebook)
        self.assertIn("def create_artifact_zip", source)

    def test_validation_analysis_is_artifact_driven_and_locked(self):
        source = self.read("run_experiment.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        for function in [
            "discover_run_archives", "load_validation_evidence",
            "aggregate_validation_conditions", "per_class_validation_summary",
            "derive_validation_analysis", "save_validation_analysis_package",
        ]:
            self.assertIn(f"def {function}", source)
        self.assertIn("allow_pickle=False", source)
        self.assertIn("std(ddof=1)", source)
        self.assertIn('metadata.get("test_policy") != "locked_not_loaded"', source)
        self.assertIn('provider.get("test_policy") != "locked_not_loaded"', source)
        self.assertIn('"scope": "validation_only"', source)
        self.assertIn('"test_evaluated": False', source)
        self.assertIn("Validation evidence import", notebook)
        self.assertIn("validation-analysis-evidence.zip", notebook)
        self.assertIn("Validation analysis and report figures", notebook)
        self.assertIn("ACTIVE_RUN_CONFIGS = []", notebook)

    def test_stage_d_is_isolated_and_not_training(self):
        data = self.read("data.py")
        model = self.read("model.py")
        training = self.read("train.py")
        runner = self.read("run_experiment.py")
        notebook = self.read("notebooks/colab_run.ipynb")
        self.assertIn("def get_final_test_loader", data)
        self.assertIn("shuffle=False", data)
        self.assertIn("def create_checkpoint_model", model)
        self.assertIn("resnet18(weights=None)", model)
        self.assertIn("def evaluate_models_once", training)
        self.assertIn("def load_stage_d_models", runner)
        self.assertIn("def run_stage_d", runner)
        self.assertIn('"test_evaluated": True', runner)
        self.assertIn('"training_performed": False', runner)
        self.assertIn("Stage D final test run", notebook)
        self.assertIn("STAGE_D_FINAL_TEST_CLAIMED", notebook)
        self.assertIn("Do not rerun after results are observed", notebook)
        self.assertIn("STAGE_D_INPUT_DIR", notebook)
        self.assertIn('Path(\\\"/content\\\")', notebook)
        self.assertIn("missing_archives", notebook)
        self.assertIn("archive_paths = [STAGE_D_INPUT_DIR", notebook)

    def test_diagnostic_plots_use_display_class_names(self):
        source = self.read("run_experiment.py")
        self.assertIn("def display_class_names", source)
        self.assertIn("xticklabels=plot_class_names", source)
        self.assertIn("yticklabels=plot_class_names", source)
        self.assertIn("axis.set_xticks(positions, plot_class_names", source)
        self.assertIn("display_class_name(truth, class_names)", source)
        self.assertIn("display_class_name(predicted, class_names)", source)

    def test_demo_notebook_is_verified_inference_only(self):
        source = self.read("demo.py")
        notebook = json.loads((ROOT / "notebooks/run_demo.ipynb").read_text(encoding="utf-8"))
        text = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertEqual(notebook["nbformat"], 4)
        for expected in [
            "DEMO_ARCHIVE_SHA256", "DEMO_CHECKPOINT_SHA256", "weights_only=True",
            'checkpoint.get("epoch") != DEMO_BEST_EPOCH', "strict=True", "model.eval()",
            "torch.inference_mode()", "transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))",
            "transforms.Normalize(",
        ]:
            self.assertIn(expected, source)
        self.assertNotIn("DataLoader", source)
        self.assertNotIn("optimizer", source.lower())
        self.assertIn("load_verified_demo_model", text)
        self.assertIn("build_validation_gallery", text)
        self.assertIn("AUDIENCE_CHOICE", text)
        self.assertIn("True labels are hidden", text)
        self.assertIn("True class:", text)
        self.assertIn("predict_image", text)
        self.assertIn("not a medical diagnostic system", text)
        self.assertIn("does not train, tune, select a checkpoint, load test data", text)
        self.assertNotIn("open_uploaded_image", text)
        self.assertNotIn("get_final_test_loader", text)
        self.assertNotIn("train_neural_mode", text)

    def test_demo_gallery_is_validation_only_and_balanced(self):
        demo = self.read("demo.py")
        provider = self.read("src/bloodmnist_baselines/data.py")
        self.assertIn("def build_validation_gallery", demo)
        self.assertIn("GALLERY_PER_CLASS = 2", demo)
        self.assertIn("manual_seed(seed)", demo)
        self.assertIn("test_policy", demo)
        gallery_provider = provider.split("def build_demo_validation_dataset", 1)[1].split(
            "def build_final_test_dataset", 1
        )[0]
        self.assertIn('split="val"', gallery_provider)
        self.assertNotIn('split="test"', gallery_provider)
        self.assertIn('"test_policy": "locked_not_loaded"', gallery_provider)


class ProviderAuditValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((ROOT / "artifacts/data_audit/audit_manifest.json").read_text(encoding="utf-8"))
        labels = {str(key): value for key, value in manifest["class_mapping"].items()}
        labels["3"] = labels["3"].replace("granulocytes (", "granulocytes(")
        medmnist: Any = types.ModuleType("medmnist")
        medmnist.BloodMNIST = type("BloodMNIST", (), {})
        medmnist.INFO = {"bloodmnist": {"label": labels}}
        torch = types.ModuleType("torch")
        torch_utils = types.ModuleType("torch.utils")
        torch_data: Any = types.ModuleType("torch.utils.data")
        torch_data.Dataset = type("Dataset", (), {})
        torch_data.Subset = type("Subset", (), {})
        modules = {"medmnist": medmnist, "torch": torch, "torch.utils": torch_utils, "torch.utils.data": torch_data}
        with patch.dict(sys.modules, modules):
            from bloodmnist_baselines import data as provider_data  # pyright: ignore[reportMissingImports]
        cls.provider_data = provider_data
        cls.upstream = dict(provider_data.CLASS_NAMES)

    def validate(self, mapping):
        with patch.object(self.provider_data, "CLASS_NAMES", self.upstream):
            self.provider_data._validate_class_mapping(mapping)

    def test_space_before_parenthesis_is_cosmetic(self):
        mapping = {str(key): value for key, value in self.upstream.items()}
        mapping["3"] = mapping["3"].replace("granulocytes(", "granulocytes (")
        self.validate(mapping)
        self.validate({str(key): value for key, value in self.upstream.items()})

    def test_meaningful_label_change_fails(self):
        mapping = {str(key): value for key, value in self.upstream.items()}
        mapping["3"] = mapping["3"].replace("immature", "mature")
        with self.assertRaisesRegex(ValueError, "class mapping differs"):
            self.validate(mapping)

    def test_swapped_assignments_fail(self):
        mapping = {str(key): value for key, value in self.upstream.items()}
        mapping["6"], mapping["7"] = mapping["7"], mapping["6"]
        with self.assertRaisesRegex(ValueError, "class mapping differs"):
            self.validate(mapping)

    def test_missing_or_extra_id_fails(self):
        mapping = {str(key): value for key, value in self.upstream.items()}
        mapping.pop("7")
        with self.assertRaisesRegex(ValueError, "class IDs differ"):
            self.validate(mapping)

    def test_non_string_label_fails(self):
        mapping = {str(key): value for key, value in self.upstream.items()}
        mapping["3"] = None
        with self.assertRaisesRegex(ValueError, "class mapping is invalid"):
            self.validate(mapping)

    def test_display_class_name_aliases_only_long_plot_label(self):
        source = (ROOT / "run_experiment.py").read_text(encoding="utf-8")
        self.assertIn("def display_class_name(class_id, class_names):", source)
        self.assertIn("3: \"immature granulocytes\"", source)
        notebook = (ROOT / "notebooks/colab_run.ipynb").read_text(encoding="utf-8")
        self.assertIn("display_class_name(label, class_names)", notebook)


if __name__ == "__main__":
    unittest.main()
