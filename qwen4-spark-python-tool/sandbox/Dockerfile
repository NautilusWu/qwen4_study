# The interpreter the model's scripts run in: Python 3.12 and the five packages the tool description promises, in the versions of our runs.
# Nothing else is needed. The runner starts it without network, read-only and without privileges.
#   docker build -t vrb-python-sandbox:1 sandbox
FROM python:3.12-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
RUN pip install --no-cache-dir --only-binary :all: numpy==2.1.0 scipy==1.18.1 sympy==1.14.0 networkx==3.6.1 pandas==2.2.3 mpmath==1.3.0
