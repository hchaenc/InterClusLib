import logging

# Progress messages are logged at INFO level; enable them with logging.basicConfig(level=logging.INFO)
logging.getLogger(__name__).addHandler(logging.NullHandler())
