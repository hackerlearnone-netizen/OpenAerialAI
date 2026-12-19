"""Ephemeral Modal job definition; import does not invoke a remote function."""
import modal

from .first_experiment import (
    APPROVAL_PHRASE,
    CPU_CORES,
    EXECUTION_SECONDS,
    MEMORY_MIB,
    SCALEDOWN_SECONDS,
    STARTUP_SECONDS,
)

app = modal.App("openaerialai-first-synthetic-training")
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("openaerialai")


@app.function(
    image=image,
    cpu=(CPU_CORES, CPU_CORES),
    memory=(MEMORY_MIB, MEMORY_MIB),
    startup_timeout=STARTUP_SECONDS,
    timeout=EXECUTION_SECONDS,
    min_containers=0,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    retries=0,
)
def train_once(approval: str) -> dict:
    # Defense in depth; the client launcher gates approval before it imports Modal.
    if approval != APPROVAL_PHRASE:
        raise PermissionError("This run has not been explicitly approved")
    from .synthetic_training import train_fixed_synthetic_experiment
    return train_fixed_synthetic_experiment()
