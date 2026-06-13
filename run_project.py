import sys
import os

# Ensure parent directory is on sys.path so 'src' package imports work
sys.path.insert(0, os.path.dirname(__file__))

import src.config as config
from src import feature_extractor, audio_constructor, vis


def main():
    print('Running project runner with config:')
    print(' extract_features=', config.extract_features)
    print(' construct=', config.construct)
    print(' visualization=', config.visualization)

    if config.extract_features:
        print('Starting feature extraction...')
        feature_extractor.extract_features_for_all_participants()

    if config.construct:
        print('Starting model construction / reconstruction...')
        recon = audio_constructor.AudioReconstructor()
        recon.reconstruct()

    if config.visualization:
        print('Starting visualization...')
        vis.plot_history()
        vis.plot_spectrograms()
        vis.plot_correlation()
        vis.plot_stgis()


if __name__ == '__main__':
    main()
