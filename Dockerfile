FROM python:3.12-slim
ADD pyriemann_qiskit /pyriemann_qiskit
ADD examples /examples
ADD setup.py /
ADD README.md /

RUN apt-get update
RUN apt-get -y install git

RUN apt-get --allow-releaseinfo-change update
RUN python -m pip install --upgrade pip uv "setuptools<72"
RUN apt-get -y install --fix-missing git-core
RUN apt-get -y install build-essential

# uv is used instead of pip: pip backtracks for ~15 min on the moabb/nemar-py/boto
# dependency tree, then falls back to building old sdists (e.g. kiwisolver) and fails.
RUN uv pip install --system ".[docs,tests]"

## Creating folders for mne data
RUN mkdir /root/mne_data
RUN mkdir /home/mne_data

ENTRYPOINT [ "python", "/examples/ERP/classify_P300_bi.py" ]
