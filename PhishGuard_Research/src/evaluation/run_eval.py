import argparse, importlib
STAGES = {
    "random":       "src.evaluation.run_random",
    "grouped":      "src.evaluation.run_grouped",
    "ablation":     "src.evaluation.run_ablation",
    "calibration":  "src.evaluation.run_calibration",
    "selective":    "src.evaluation.run_selective",
    "temporal":     "src.evaluation.run_temporal",
    "cross_dataset":"src.evaluation.run_cross_dataset",
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    importlib.import_module(STAGES[args.stage]).run()