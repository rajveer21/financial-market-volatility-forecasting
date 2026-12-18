"""Adapters for pretrained time-series foundation models."""
import numpy as np
import torch


def chronos_call(pipeline, prediction_length, num_samples=20):
    """Wrap a Chronos pipeline in a batched callable returning median paths."""
    def call(contexts):
        samples = pipeline.predict(
            [torch.tensor(np.asarray(context), dtype=torch.float32) for context in contexts],
            prediction_length=prediction_length,
            num_samples=num_samples,
        )
        return np.median(samples.float().cpu().numpy(), axis=1)
    return call


def timesfm_call(model, prediction_length):
    """Wrap a TimesFM model in a callable returning point forecast paths."""
    def call(contexts):
        tensors = [
            torch.tensor(np.asarray(context), dtype=torch.float32, device=model.device)
            for context in contexts
        ]
        with torch.no_grad():
            output = model(past_values=tensors, return_dict=True)
        return output.mean_predictions[:, :prediction_length].float().cpu().numpy()
    return call


def forecast_steps(call, values, origins, context_length, log_input=False, batch_size=64):
    """Build rolling contexts and optionally standardise log inputs."""
    output = []
    for start in range(0, len(origins), batch_size):
        windows = [
            values[origin - context_length + 1:origin + 1]
            for origin in origins[start:start + batch_size]
        ]
        if log_input:
            logs = np.log(np.asarray(windows))
            centre = logs.mean(axis=1)
            scale = np.maximum(logs.std(axis=1), 1e-6)
            inputs = list((logs - centre[:, None]) / scale[:, None])
        else:
            inputs = windows

        steps = np.asarray(call(inputs))
        if log_input:
            steps = np.exp(steps * scale[:, None] + centre[:, None])
        output.append(steps)
    return np.vstack(output)
