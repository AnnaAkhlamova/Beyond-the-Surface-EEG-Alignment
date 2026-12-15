"""THINGS-EEG2 loaders. The two split types are kept in separate modules:

    from eeg_data.within_subject import within_subject
    from eeg_data.loso import loso
    import eeg_data                      # eeg_data.configure(...), eeg_data.info(), eeg_data.train_files(), eeg_data.test_files()
"""
from .common import configure, info, test_files, train_files

__all__ = ['configure', 'info', 'train_files', 'test_files']
