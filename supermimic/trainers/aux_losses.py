"""Auxiliary losses used by the migrated tracking objective."""


def self_imitation(weight, action, recorded_action, action_scale):
    return (weight * (((action - recorded_action) * action_scale) ** 2).mean(-1)).mean()


def keypoint_reconstruction(prediction, reference):
    return ((prediction - reference) ** 2).mean()


def kinematic_reconstruction(predictions, reference):
    """Reconstruct the same motion target from every encoder's quantized token."""
    return sum(keypoint_reconstruction(prediction, reference) for prediction in predictions) / len(predictions)


def latent_alignment(latents):
    """Match the pre-quantization latents of each pair for the same reference frame."""
    pairs = [(a, b) for i, a in enumerate(latents) for b in latents[i + 1:]]
    return sum(keypoint_reconstruction(a, b) for a, b in pairs) / len(pairs)


def grasp_estimation(prediction, reference):
    return ((prediction - reference) ** 2).mean(0)
