"""
Lightweight runtime guards for confused sign pairs.
Core guards run always; advanced trajectory checks are optional.
"""
import numpy as np

# Signs that the model often confuses in live inference
CONFUSION_GROUPS = [
    frozenset({"FEEL", "HAPPY", "SORRY", "PLEASE"}),
    frozenset({"BAD", "THANKYOU"}),
    frozenset({"EAT", "HOME", "DRINK", "KNOW"}),
    frozenset({"I", "MY", "YOU"}),
]

HIGH_RISK_SIGNS = frozenset({"I", "FEEL", "HAPPY", "SORRY", "PLEASE", "BAD", "THANKYOU", "EAT", "HOME", "KNOW"})


def signs_in_same_group(a, b):
    for group in CONFUSION_GROUPS:
        if a in group and b in group:
            return True
    return False


def get_top2(probabilities, signs):
    """Return (top1_sign, top1_prob, top2_sign, top2_prob, margin)."""
    probs = probabilities[0].detach().cpu().numpy()
    order = np.argsort(probs)[::-1]
    i1, i2 = int(order[0]), int(order[1])
    p1, p2 = float(probs[i1]), float(probs[i2])
    return signs[i1], p1, signs[i2], p2, p1 - p2


def get_active_wrist(results, has_lh, has_rh, pl):
    if has_rh:
        lm = results.right_hand_landmarks.landmark[0]
        return lm.y, lm.x
    if has_lh:
        lm = results.left_hand_landmarks.landmark[0]
        return lm.y, lm.x
    if pl:
        return pl[16].y, pl[16].x
    return 0.5, 0.5


def get_body_metrics(pl):
    left_shoulder, right_shoulder = pl[11], pl[12]
    left_hip, right_hip = pl[23], pl[24]
    mid_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    mid_hip_y = (left_hip.y + right_hip.y) / 2
    torso_height = max(0.1, abs(mid_hip_y - mid_shoulder_y))
    shoulder_width = max(0.1, abs(left_shoulder.x - right_shoulder.x))
    midline_x = (left_shoulder.x + right_shoulder.x) / 2
    neck_y = mid_shoulder_y - 0.12 * torso_height
    return mid_shoulder_y, mid_hip_y, torso_height, shoulder_width, midline_x, neck_y


def apply_confusion_disambiguation(predicted_sign, predicted_class, probabilities, signs, active_fingers, emotion, results=None, margin_thresh=0.04):
    """
    Resolve tie predictions between commonly confused signs using shape, vertical height, and probabilities.
    Returns (predicted_sign, predicted_class, rejected_reason or None).
    """
    top1, p1, top2, p2, margin = get_top2(probabilities, signs)

    # If the neural network is highly confident (p1 >= 0.75), trust its predictions directly!
    # Otherwise, apply active biometric re-routing to resolve the ambiguity.
    if p1 < 0.75:
        # Check if top1 and top2 are in the same confusion group
        in_same_group = signs_in_same_group(top1, top2)
        
        # Apply overrides only if the model is genuinely confused (margin < 0.25)
        if in_same_group and margin < 0.25:
            
            # --- STOMACH vs Chest Zone Signs (FEEL, HAPPY, SORRY, PLEASE) ---
            if {top1, top2}.issubset({"FEEL", "HAPPY", "SORRY", "PLEASE", "STOMACH"}):
                if results and results.pose_landmarks:
                    pl = results.pose_landmarks.landmark
                    has_lh = results.left_hand_landmarks is not None
                    has_rh = results.right_hand_landmarks is not None
                    mid_shoulder_y, _, torso_height, _, _, _ = get_body_metrics(pl)
                    wrist_y, _ = get_active_wrist(results, has_lh, has_rh, pl)
                    
                    # Hand is low near stomach -> force STOMACH
                    if wrist_y >= mid_shoulder_y + 0.3 * torso_height and "STOMACH" in {top1, top2}:
                        if predicted_sign != "STOMACH":
                            return "STOMACH", signs.index("STOMACH"), f"Hand low down near stomach (wrist_y: {wrist_y:.2f}) -> override to STOMACH"
                    
                    # Hand is high near chest -> force chest signs
                    elif wrist_y < mid_shoulder_y + 0.15 * torso_height and predicted_sign == "STOMACH":
                        alt = top2 if top1 == "STOMACH" else top1
                        if alt in {"FEEL", "HAPPY", "SORRY", "PLEASE"}:
                            if active_fingers != -1:
                                if active_fingers <= 2 and "SORRY" in {top1, top2}:
                                    return "SORRY", signs.index("SORRY"), "Hand high near chest, fist shape -> override STOMACH to SORRY"
                                elif active_fingers >= 3:
                                    return alt, signs.index(alt), f"Hand high near chest, open hand -> override STOMACH to {alt}"
                            else:
                                return alt, signs.index(alt), f"Hand high near chest -> override STOMACH to {alt}"
                
                # Default non-spatial shape checks
                elif active_fingers != -1:
                    if active_fingers <= 2 and "SORRY" in {top1, top2} and predicted_sign != "SORRY":
                        return "SORRY", signs.index("SORRY"), "Fist shape detected -> override to SORRY"
                    if active_fingers >= 3 and predicted_sign == "SORRY":
                        alt = top2 if top1 == "SORRY" else top1
                        if alt in {"FEEL", "PLEASE", "HAPPY"}:
                            return alt, signs.index(alt), f"Open hand shape detected -> override SORRY to {alt}"

            # --- WANT vs THANKYOU vs BAD ---
            if {top1, top2}.issubset({"BAD", "THANKYOU", "WANT"}):
                if results and results.pose_landmarks:
                    pl = results.pose_landmarks.landmark
                    has_lh = results.left_hand_landmarks is not None
                    has_rh = results.right_hand_landmarks is not None
                    mid_shoulder_y, _, torso_height, _, _, neck_y = get_body_metrics(pl)
                    wrist_y, _ = get_active_wrist(results, has_lh, has_rh, pl)
                    
                    # Hand is low (below neck) -> force WANT
                    if wrist_y > neck_y + 0.05 * torso_height and predicted_sign == "THANKYOU" and "WANT" in {top1, top2}:
                        return "WANT", signs.index("WANT"), "Hand is below neck -> override THANKYOU to WANT"
                    
                    # Hand is high (chin/lips level) -> force THANKYOU
                    elif wrist_y <= neck_y and predicted_sign == "WANT" and "THANKYOU" in {top1, top2}:
                        return "THANKYOU", signs.index("THANKYOU"), "Hand touches mouth level -> override WANT to THANKYOU"
                
                # Cross reference facial emotion to resolve BAD vs THANKYOU
                if emotion == "Happy" and "THANKYOU" in {top1, top2} and predicted_sign != "THANKYOU":
                    return "THANKYOU", signs.index("THANKYOU"), "Smiling face detected -> override to THANKYOU"
                elif emotion in {"Serious", "Neutral"} and "BAD" in {top1, top2} and predicted_sign != "BAD":
                    return "BAD", signs.index("BAD"), "Serious/Neutral face detected -> override to BAD"

            # --- I vs MY chest point ---
            if {top1, top2}.issubset({"I", "MY", "YOU"}):
                if active_fingers != -1:
                    if active_fingers <= 2 and "I" in {top1, top2} and predicted_sign != "I":
                        return "I", signs.index("I"), "Closed fist/pointing finger -> override to I"
                    if active_fingers >= 3 and "MY" in {top1, top2} and predicted_sign != "MY":
                        return "MY", signs.index("MY"), "Open flat hand -> override to MY"

            # --- EAT vs HOME vs DRINK vs KNOW ---
            if {top1, top2}.issubset({"EAT", "HOME", "DRINK", "KNOW"}):
                if active_fingers != -1:
                    # Pointed or pinched fingers (fingers <= 2) imply EAT, DRINK, or KNOW
                    if active_fingers <= 2 and predicted_sign == "HOME":
                        alt = top2 if top1 == "HOME" else top1
                        if alt in {"EAT", "DRINK", "KNOW"}:
                            return alt, signs.index(alt), f"Pointing/pinched fingers (fingers: {active_fingers}) -> override HOME to {alt}"
                    
                    # Flat open hand (fingers >= 3) strongly implies HOME
                    if active_fingers >= 3 and "HOME" in {top1, top2} and predicted_sign in {"EAT", "DRINK", "KNOW"}:
                        return "HOME", signs.index("HOME"), f"Open hand detected (fingers: {active_fingers}) -> override {predicted_sign} to HOME"

    return predicted_sign, predicted_class, None


def apply_core_guards(predicted_sign, confidence, probabilities, signs, results, active_fingers, is_resting, is_stable, margin_thresh=0.04):
    """
    Always-on guards to stop hallucinations without needing the full heuristic toggle.
    Returns (predicted_sign, is_verified, reason).
    """
    top1, p1, top2, p2, margin = get_top2(probabilities, signs)

    # Let the model settle if hands are in extremely wild rapid flight
    if not is_stable and confidence < 0.65 and predicted_sign in HIGH_RISK_SIGNS:
        return "IDLE", False, "Hands still moving rapidly between signs"

    if is_resting:
        return "IDLE", False, "Hands in rest position near hips"

    # If the neural network is extremely confident (confidence >= 0.85), trust its predictions directly!
    # Bypass all structural/shape guards to prevent false rejections due to camera landmark jitter.
    if confidence >= 0.85:
        return predicted_sign, True, None

    # Relaxed bar for pronoun I (most common static state override)
    if predicted_sign == "I":
        if confidence < 0.60:
            return "IDLE", False, f"I confidence too low ({confidence:.2f})"
        if active_fingers != -1 and (active_fingers < 1 or active_fingers > 2):
            return "IDLE", False, f"I needs pointing finger (got {active_fingers})"

    # Relaxed hand-shape verification limits
    if active_fingers != -1:
        if predicted_sign == "SORRY" and active_fingers > 2:
            return "IDLE", False, "SORRY cannot be signed with fully open hand"
        if predicted_sign in {"PLEASE", "HAPPY", "THANKYOU"} and active_fingers < 2:
            return "IDLE", False, f"{predicted_sign} cannot be signed with closed fist"
        if predicted_sign == "FEEL" and active_fingers < 2:
            return "IDLE", False, "FEEL needs open or pointing hand"

    # Spatial checks for EAT, HOME, DRINK, KNOW (highly relaxed to accommodate user seating differences)
    if results.pose_landmarks and predicted_sign in {"EAT", "HOME", "DRINK", "KNOW"}:
        pl = results.pose_landmarks.landmark
        has_lh = results.left_hand_landmarks is not None
        has_rh = results.right_hand_landmarks is not None
        mid_shoulder_y, _, torso_height, _, _, _ = get_body_metrics(pl)
        wrist_y, _ = get_active_wrist(results, has_lh, has_rh, pl)

        # Hands must at least be raised near chest/shoulders or head level
        if wrist_y > mid_shoulder_y + 0.65 * torso_height:
            return "IDLE", False, f"{predicted_sign} rejected - hand is below shoulders"

    # Much lower confidence requirement for high-risk signs (0.55 instead of 0.84)
    if predicted_sign in HIGH_RISK_SIGNS - {"I"} and confidence < 0.55:
        return "IDLE", False, f"{predicted_sign} confidence too low ({confidence:.2f})"

    return predicted_sign, True, None
