import math

EPSILON = 1e-15

def _validate_parameters(predictions, targets):
    """helper function to validate parameters, make sure predictions and targets are the same length and not empty"""
    if len(predictions) != len(targets):
        raise ValueError("prediction and target must have the same length")
    if len(predictions) == 0 or len(targets) == 0:
        raise ValueError("prediction and target must not be empty")

def mse(predictions, targets):
    """Mean Squared Error loss function between predictions and targets"""
    _validate_parameters(predictions, targets)

    squared_error_accumulator = 0.0

    for prediction, target in zip(predictions, targets):
        squared_error_accumulator += (prediction - target) ** 2

    return squared_error_accumulator / len(predictions)

def mae(predictions, targets):
    """Mean Absolute Error loss function between predictions and targets"""
    _validate_parameters(predictions, targets)

    absolute_error_accumulator = 0.0
    for prediction, target in zip(predictions, targets):
        absolute_error_accumulator += abs(prediction - target)

    return absolute_error_accumulator / len(predictions)

def bce(predictions, targets):
    """Binary Cross Entropy loss function between predictions and targets, clipping predictions using epsilon, targets must between 1 and 0"""
    _validate_parameters(predictions, targets)

    bce_accumulator = 0.0

    for prediction, target in zip(predictions, targets):
        if not (0 <= prediction <= 1):
            raise ValueError("prediction must be between 0 and 1")
        if target not in (0, 1):
            raise ValueError("target must be 0 or 1")

        clipped_prediction = min(max(prediction, EPSILON), 1 - EPSILON)

        bce_accumulator += -(target*math.log(clipped_prediction) + (1.0-target)*math.log(1.0-clipped_prediction))

    return bce_accumulator / len(predictions)
