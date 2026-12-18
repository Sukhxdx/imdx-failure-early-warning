"""Single scoring path used by the API and by `make predict`.

decision is 1 (alert), 0 (ok) or -1 (review).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from imdx.config import ARTIFACT_PATH, SAFE_COLUMNS, THRESHOLD


class Predictor:
    def __init__(self, artifact: dict):
        self.model = artifact["model"]
        self.guard = artifact["guard"]
        self.calibrator = artifact["calibrator"]
        self.threshold = float(artifact.get("threshold", THRESHOLD))
        self.model_version = artifact["model_version"]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Predictor":
        import joblib

        artifact = joblib.load(Path(path) if path else ARTIFACT_PATH)
        return cls(artifact)

    def _probabilities(self, df: pd.DataFrame) -> np.ndarray:
        p = np.asarray(self.model.predict_proba(df), dtype=float)
        if self.calibrator is not None:
            p = np.asarray(self.calibrator.transform(p), dtype=float)
        return p

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        # Median fill is only so the linear model can still emit a probability
        # for a row the guard will send to review. It does not change the decision.
        for column in ("size_mb", "hour_of_day", "day_of_week", "concurrent_jobs", "queue_depth", "dest_latency_ms", "chunk_size_mb", "quota_warning"):
            if frame[column].isna().any():
                fill = float(np.nanmedian(pd.to_numeric(frame[column], errors="coerce")))
                if not np.isfinite(fill):
                    fill = 0.0
                frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(fill)
        p = self._probabilities(frame)
        review = self.guard.review_mask(df)
        decision = np.where(review, -1, np.where(p > self.threshold, 1, 0)).astype(int)
        reasons = self.model.explain(frame)
        out = pd.DataFrame(
            {
                "job_id": df["job_id"].astype(str).to_numpy(),
                "p_fail": p,
                "decision": decision,
            }
        )
        out.attrs["reasons"] = reasons
        out.attrs["model_version"] = self.model_version
        return out

    def score_records(self, records: list[dict]) -> list[dict]:
        frame = pd.DataFrame(records)
        missing = [column for column in SAFE_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        scored = self.score_frame(frame[SAFE_COLUMNS])
        reasons = scored.attrs["reasons"]
        version = scored.attrs["model_version"]
        rows = []
        for i, record in enumerate(scored.to_dict(orient="records")):
            rows.append(
                {
                    "p_fail": float(record["p_fail"]),
                    "decision": int(record["decision"]),
                    "reasons": reasons[i],
                    "model_version": version,
                }
            )
        return rows
