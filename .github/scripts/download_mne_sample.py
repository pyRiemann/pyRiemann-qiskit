"""Download the MNE sample dataset from its GitHub mirror.

Up to version 1.13.2, MNE downloads this dataset from osf.io, and the CI fails
when osf.io is down. MNE still checks the hash of the file. Once the dataset is
in place, tests and examples use it without downloading it again.

This script can be removed when a release of MNE uses the mirror by default.
"""

from mne.datasets import config, sample

config.MNE_DATASETS["sample"]["url"] = (
    "https://github.com/mne-tools/mne-data/releases/download/"
    "sample-6/MNE-sample-data-processed.tar.gz"
)

print(sample.data_path())
