import os

# Official ONNX Runtime wheels upload usage events unless this is set before the first import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
