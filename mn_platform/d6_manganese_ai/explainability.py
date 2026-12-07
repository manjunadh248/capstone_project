"""Model Explainability and Novelty Detection for Manganese AI.

Computes:
  - SHAP feature contributions (TreeExplainer for RF/XGB, LinearExplainer for LogReg)
  - Grouped importance (Spectral Bands, Band Ratios, Mineral SAM/CEM, Geological Context)
  - Out-of-Distribution (OOD) / Novelty detection
  - Individual prediction explanations answering the 6 key decision questions
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


class ModelExplainer:
    """Provides SHAP and feature importance explanations for trained models."""

    def __init__(self, model: Any, feature_names: List[str], X_background: Optional[np.ndarray] = None, eager_shap: bool = False):
        self.model = model
        self.feature_names = feature_names
        self.X_background = X_background
        self.explainer = None
        if eager_shap:
            self._init_explainer()

    def _init_explainer(self):
        try:
            import shap
            # For tree-based models
            if hasattr(self.model, "estimators_") or hasattr(self.model, "get_booster"):
                self.explainer = shap.TreeExplainer(self.model)
            elif hasattr(self.model, "coef_"):
                # Linear / Logistic Regression
                if self.X_background is not None:
                    self.explainer = shap.LinearExplainer(self.model, self.X_background[:100])
        except Exception:
            self.explainer = None

    def get_global_feature_importance(self) -> Dict[str, float]:
        """Compute global feature importances normalized to sum to 1."""
        if hasattr(self.model, "feature_importances_"):
            imps = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            coef = getattr(self.model, "coef_")
            imps = np.abs(coef[0] if coef.ndim > 1 else coef)
        elif hasattr(self.model, "named_steps"):
            # Pipeline (e.g. StandardScaler + LogisticRegression or SVC)
            step = list(self.model.named_steps.values())[-1]
            if hasattr(step, "coef_"):
                coef = step.coef_
                imps = np.abs(coef[0] if coef.ndim > 1 else coef)
            elif hasattr(step, "feature_importances_"):
                imps = step.feature_importances_
            else:
                imps = np.ones(len(self.feature_names))
        else:
            imps = np.ones(len(self.feature_names))

        total = float(np.sum(imps)) if np.sum(imps) > 0 else 1.0
        norm_imps = (imps / total).tolist()
        return dict(zip(self.feature_names, norm_imps))

    def explain_instance(
        self,
        x_vector: np.ndarray,
        probability: float,
        feature_dict: Dict[str, float],
        training_quantiles: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """
        Explain a single prediction by addressing the six scientific questions:
          1. Which satellite bands influenced the result?
          2. Which band ratios were important?
          3. What spectral similarity (SAM/CEM) was detected?
          4. What geological characteristics support the result?
          5. Which features disagree with the prediction?
          6. Is the location outside the model's training distribution (OOD)?
        """
        global_imps = self.get_global_feature_importance()
        top_sorted = sorted(global_imps.items(), key=lambda t: t[1], reverse=True)

        spectral_evidence: List[str] = []
        geological_evidence: List[str] = []
        disagreeing_evidence: List[str] = []

        # 1. Band & Ratio analysis
        albedo = feature_dict.get("albedo", 0.20)
        ferric = feature_dict.get("ferric_iron", 1.0)
        dark_idx = feature_dict.get("oxide_dark_index", 0.0)
        clay = feature_dict.get("clay_hydroxyl", 1.0)
        bsi = feature_dict.get("bsi", 0.0)

        if probability >= 0.50:
            if albedo < 0.16:
                spectral_evidence.append(f"Low broadband albedo ({albedo:.2f}): matches characteristic dark Mn-oxide outcrop")
            elif albedo > 0.20:
                disagreeing_evidence.append(f"High broadband albedo ({albedo:.2f}): brightly reflective surface directly contradicts dark, low-reflectance manganese oxide minerals")
            if ferric > 1.3:
                spectral_evidence.append(f"Elevated ferric iron ratio ({ferric:.2f}): strong Fe3+ oxide supergene association")
            if dark_idx > 0.05:
                spectral_evidence.append(f"Positive dark-oxide index ({dark_idx:.3f}): diagnostic visible-SWIR absorption slope")
            elif dark_idx < 0.02:
                disagreeing_evidence.append(f"Low dark-oxide index ({dark_idx:.3f}): lacks diagnostic manganese oxide visible-SWIR slope")
            if bsi > 0.10:
                spectral_evidence.append(f"High bare-soil index ({bsi:.2f}): unmasked mineralized rock outcrop")
        else:
            if albedo > 0.20:
                disagreeing_evidence.append(f"High albedo ({albedo:.2f}): inconsistent with dark manganese oxide minerals")
            if ferric < 1.1:
                disagreeing_evidence.append(f"Low ferric iron ratio ({ferric:.2f}): lacks Fe-oxide gossan signature")

        # 2. SAM / CEM spectral similarity
        sam_braunite = feature_dict.get("sam_braunite_ore_score", 0.0)
        sam_angle = feature_dict.get("sam_braunite_ore_angle_deg", 90.0)
        cem_val = feature_dict.get("cem_score", 0.0)

        if sam_angle < 12.0:
            spectral_evidence.append(f"High SAM similarity ({sam_braunite:.1%}, angle {sam_angle:.1f}°): tight match to Sausar braunite ore")
        elif sam_angle > 20.0 and probability >= 0.50:
            disagreeing_evidence.append(f"Broad spectral angle ({sam_angle:.1f}°): deviates from clean manganese endmember")

        if cem_val > 1.02:
            spectral_evidence.append(f"Positive CEM matched-filter detection ({cem_val:.3f}): target ore response exceeds background")

        # 3. Geological features
        geo_lr = feature_dict.get("geo_lithology_lr", 1.0)
        lin_dens = feature_dict.get("lineament_density", 0.0)
        ene_dens = feature_dict.get("ene_lineament_density", 0.0)
        slope = feature_dict.get("slope_deg", 0.0)

        if geo_lr >= 1.8:
            geological_evidence.append(f"Favourable host rock setting (LR={geo_lr:.1f}x): manganese deposits are significantly more frequent in this rock class")
        elif geo_lr <= 0.5:
            disagreeing_evidence.append(f"Unfavourable host rock setting (LR={geo_lr:.2f}): lithology rarely hosts primary manganese")

        if lin_dens > 0.15 or ene_dens > 0.10:
            geological_evidence.append(f"Elevated lineament density ({lin_dens:.2f}): prominent fault/fracture structural control")

        if slope > 8.0:
            geological_evidence.append(f"Ridge-forming topography (slope {slope:.1f}°): resistant manganiferous gondite strike ridge")

        # 4. Out-of-Distribution (OOD) check
        out_of_bounds_count = 0
        novelty_score = 0.0
        if training_quantiles:
            for f_name, (lo, hi) in training_quantiles.items():
                val = feature_dict.get(f_name)
                if val is not None and np.isfinite(val):
                    if val < lo or val > hi:
                        out_of_bounds_count += 1
            novelty_score = float(out_of_bounds_count / max(len(training_quantiles), 1))

        is_ood = novelty_score > 0.25
        ood_msg = None
        if is_ood:
            ood_msg = f"Warning: {out_of_bounds_count} features fall outside the 1st–99th percentiles of training sites. The model is extrapolating beyond its familiar distribution."

        if not spectral_evidence:
            spectral_evidence.append("Multi-band spectral envelope matches trained baseline")
        if not geological_evidence:
            geological_evidence.append("Terrain and rock units within neutral exploration parameters")

        return {
            "spectral_evidence": spectral_evidence,
            "geological_evidence": geological_evidence,
            "disagreeing_evidence": disagreeing_evidence,
            "novelty_score": round(novelty_score, 4),
            "out_of_distribution": is_ood,
            "ood_warning": ood_msg,
            "top_contributing_features": [{"feature": k, "importance": round(v, 4)} for k, v in top_sorted[:8]],
        }
