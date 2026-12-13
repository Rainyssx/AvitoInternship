"""Логирование экспериментов: result.json + metrics.csv + MLflow (если установлен).

ВАЖНО: result.json и metrics.csv пишутся ПОСЛЕ КАЖДОЙ эпохи (инкрементально),
поэтому результаты сохраняются даже при прерывании обучения (Ctrl+C).
"""
import csv
import json
import time
from pathlib import Path


class ExperimentLogger:
    def __init__(self, experiment, run_name, params, output_dir, dataset=None):
        self.experiment = experiment
        self.run_name = run_name
        self.params = dict(params)
        self.dataset = dict(dataset or {})
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history = []
        self.best = None
        self.start = time.time()
        self._mlflow = None
        self._init_mlflow()

    def _init_mlflow(self):
        try:
            import mlflow
            track_dir = Path(__file__).resolve().parents[1] / "mlflow"
            track_dir.mkdir(parents=True, exist_ok=True)
            db = (track_dir / "mlflow.db").as_posix()
            mlflow.set_tracking_uri(f"sqlite:///{db}")
            mlflow.set_experiment(self.experiment)
            mlflow.start_run(run_name=self.run_name)
            mlflow.log_params(self.params)
            if self.dataset:
                mlflow.log_params({f"data_{k}": v for k, v in self.dataset.items()})
            self._mlflow = mlflow
            print(f"[tracking] MLflow: sqlite:///{db}")
        except Exception as e:  # noqa: BLE001
            print(f"[tracking] MLflow недоступен ({e}); пишу только result.json")

    def _write_result(self):
        result = {
            "experiment": self.experiment,
            "run_name": self.run_name,
            "params": self.params,
            "dataset": self.dataset,
            "history": self.history,
            "best": self.best,
            "duration_sec": round(time.time() - self.start, 1),
        }
        out = self.output_dir / "result.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        if self.history:
            verts = list(self.history[0]["f1"].keys())
            with open(self.output_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "loss", "macro_f1"] + verts)
                for rec in self.history:
                    w.writerow([rec["epoch"], rec["loss"], rec["macro_f1"]]
                               + [rec["f1"].get(v) for v in verts])
        return out

    def log_epoch(self, epoch, loss, macro_f1, f1s):
        self.history.append({"epoch": epoch, "loss": loss, "macro_f1": macro_f1, "f1": f1s})
        if self._mlflow:
            try:
                self._mlflow.log_metrics({"loss": loss, "macro_f1": macro_f1}, step=epoch)
                for v, f in f1s.items():
                    self._mlflow.log_metric(f"f1_{v}", f, step=epoch)
            except Exception:  # noqa: BLE001
                pass
        # инкрементально сохраняем результат уже после этой эпохи
        self._write_result()

    def set_best(self, epoch, macro_f1, f1s):
        self.best = {"epoch": epoch, "macro_f1": macro_f1, "f1": f1s}
        self._write_result()

    def finish(self):
        out = self._write_result()
        if self._mlflow:
            try:
                self._mlflow.log_artifact(str(out))
                self._mlflow.end_run()
            except Exception:  # noqa: BLE001
                pass
        print(f"[tracking] сохранено: {out}")
