"""Auxiliary losses used by the migrated tracking objective."""


def self_imitation(weight, action, recorded_action, action_scale):
    return (weight * (((action - recorded_action) * action_scale) ** 2).mean(-1)).mean()


def keypoint_reconstruction(prediction, reference):
    return ((prediction - reference) ** 2).mean()


def grasp_estimation(prediction, reference):
    return ((prediction - reference) ** 2).mean(0)
