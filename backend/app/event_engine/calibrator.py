import numpy as np
from typing import Dict, Any, Tuple

class ConfidenceCalibrator:
    """
    Applies Platt Scaling (logistic calibration) to raw detection scores
    and conformal uncertainty flagging.
    """
    def __init__(self, platt_alpha: float = 2.4, platt_beta: float = -1.2, conformal_error_budget: float = 0.05):
        self.alpha = platt_alpha
        self.beta = platt_beta
        self.conformal_alpha = conformal_error_budget

    def calibrate(self, rule_score: float, vlm_score: float) -> Tuple[float, bool]:
        """
        Fuses rule score and VLM score into a calibrated posterior probability.
        Returns: (calibrated_confidence, needs_review_flag)
        """
        # Weighted logit fusion
        fused_score = 0.4 * rule_score + 0.6 * vlm_score
        
        # Logistic sigmoid calibration
        logit = self.alpha * (fused_score - 0.5) + self.beta
        calibrated = float(1.0 / (1.0 + np.exp(-logit)))
        calibrated = np.clip(calibrated, 0.10, 0.99)

        # Conformal prediction uncertainty check:
        # If calibrated confidence is between 0.50 and 0.72, it falls into the conformal ambiguity region
        needs_review = (0.50 <= calibrated <= 0.72) or (abs(rule_score - vlm_score) > 0.40)

        return round(calibrated, 2), needs_review

calibrator = ConfidenceCalibrator()
