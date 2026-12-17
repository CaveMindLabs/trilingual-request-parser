# The whole toolbox in one image: nothing to install on the machine but Docker and
# the graphics card's driver.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 PYTHONPATH=/work/src
WORKDIR /work
COPY requirements.txt .
RUN pip install -r requirements.txt
