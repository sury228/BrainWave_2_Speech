# import os
# import numpy as np
# import scipy.io.wavfile as wavfile
# from scipy.stats import pearsonr
# from sklearn.model_selection import KFold
# from sklearn.decomposition import PCA
# from sklearn.linear_model import LinearRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# import src.reconstructWave as rW
# import src.MelFilterBank as mel
# import src.config as config
# from src.models import NeuroInceptDecoder, FCN, CNN, inceptDecoder, WaveNetDecoder
# # from tensorflow.keras.callbacks import EarlyStopping
# import pandas as pd
# from pathlib import Path
# from scipy.signal import stft
# from tensorflow.keras.optimizers import Adam

# import pdb

# class AudioReconstructor:
#     def __init__(self,  num_random=1000, win_length=0.05, frame_shift=0.01, audio_sr=16000):
#         print("Initializing AudioReconstructor...")
#         self.num_random = num_random
#         self.win_length = win_length
#         self.frame_shift = frame_shift
#         self.audio_sr = audio_sr
#         self.mel_filter_bank = None

#     def create_audio(self, spectrogram):
#         print("Creating audio from spectrogram...")
        
        

#     def evaluate_fold(self,reconstructed_spectrogram, y_test):
#         print("Evaluating fold...")
        
#         correlations = np.zeros(y_test.shape[1])
#         for spec_bin in range(y_test.shape[1]):
#             r, _ = pearsonr(y_test[:, spec_bin], reconstructed_spectrogram[:, spec_bin])
#             correlations[spec_bin] = r
#         return correlations

    

#     def reconstruct(self):
#         print("Starting reconstruction process...")
#         feature_path = config.features_dir
#         result_path = config.results_dir
#         participants = ['sub-%02d' % i for i in range(1, 11)]
        
#         destination = Path(config.current_dir, 'WaveNet')
#         os.makedirs(destination, exist_ok=True)
#         # early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
#         losses = []
#         mean_correlations = []
#         stgis = []
#         stds_corr = []
#         stds_stgi = []
        
#         for p_idx, participant in enumerate(participants):
#             print(f'Processing participant {participant}...')

#             spectrograms = np.load(os.path.join(feature_path, f'{participant}_spec.npy'))
#             features = np.load(os.path.join(feature_path, f'{participant}_feat.npy'))
            
#             print("Normalizing data...")
#             features = self._normalize_data(features)

#             X, y = features, spectrograms 
#             x_train, x_test, y_train, y_test = train_test_split(X, y)

#             x_train = x_train.reshape(x_train.shape[0], 9, -1)
#             x_test = x_test.reshape(x_test.shape[0], 9, -1)


#             decoder = WaveNetDecoder(
#                 input_shape=(x_train.shape[1], x_train.shape[2]),
#                 output_shape=y_train.shape[1]
#             )
            
#             self.estimator = decoder.build_model()
#             self.estimator.compile(
#                 optimizer=Adam(learning_rate=0.001),
#                 loss='mse'
#             )

#             self.estimator.summary()

#             history = self.estimator.fit(x_train, y_train, 
#                                batch_size=config.batch_size, epochs=config.epochs, 
#                                validation_data=(x_test, y_test)
        
#             )
#             self.save_spectrograms(destination,features, spectrograms)

#             reconstructed_spectrograms = self.estimator.predict(x_test)

#             correlations, stgi = self.eveluate_on_random_folds(reconstructed_spectrograms, y_test)
            
#             print(f'{participant} has mean coorelation of {np.mean(correlations)}, stgi {np.mean(stgi)}')
            
#             name = Path(destination, participant)
#             np.save(f'{name}_corr.npy', correlations)
#             np.save(f'{name}_stgi.npy', stgi)
            
#             losses.append(history.history['val_loss'][-1])
#             stgis.append(np.mean(np.mean(stgi, axis=1)))
#             mean_correlations.append(np.mean(np.mean(correlations, axis=1)))
#             stds_corr.append(np.std(np.mean(correlations, axis=1)))
#             stds_stgi.append(np.std(np.mean(stgi, axis=1)))
#             history = pd.DataFrame(history.history)
#             history.to_csv(Path(destination, f'{participant}.csv'))
            

#         results = {'participant': participants, 
#                    'MSE': losses, 
#                    'correlations': mean_correlations,
#                    'std_corr': stds_corr,
#                    'stgi': stgis,
#                    'std_stgi': stds_stgi
#         }
#         results = pd.DataFrame(results)
#         # Save evaluation results
#         print("Saving evaluation results...")
#         results.to_csv(Path(destination, 'results.csv'))
    
    
#     def save_spectrograms(self,destination,  features, spectrograms):
#         features = features.reshape(features.shape[0], 9, -1)
#         #destination = Path(config.current_dir, 'Reconstructed')
#         #os.makedirs(destination, exist_ok=True)
#         print('Saving original and reconstructed in ', destination)
#         predicted = self.estimator.predict(features)
#         np.save(Path(destination, 'predicted.npy'), predicted)
#         np.save(Path(destination, 'original.npy'), spectrograms)

    
    
#     def _normalize_data(self, features):
#         print("Normalizing features using training data statistics...")
#         sclaer = StandardScaler()
#         features = sclaer.fit_transform(features)
#         return features
        
#     def calculate_stgi(self, original_spectrograms, predicted_spectrograms, threshold=0):
#         """
#         Calculate the Spectro-Temporal Glimpsing Index (STGI) for each pair of original and predicted spectrograms.

#         Parameters:
#         - original_spectrograms (np.ndarray): Array of 2D matrices representing original Mel spectrograms (shape: num_samples x time x frequency).
#         - predicted_spectrograms (np.ndarray): Array of 2D matrices representing predicted Mel spectrograms (shape: num_samples x time x frequency).
#         - threshold (float): SNR threshold to determine glimpses. Default is 0 dB.

#         Returns:
#         - stgis (list of floats): List of STGI values for each spectrogram pair.
#         """
#         epsilon = 1e-10
#         num_samples = original_spectrograms.shape[0]
#         stgis = []

#         for index in range(num_samples):
#             # Ensure non-zero values to avoid issues in log computation
#             original_spectrogram = np.maximum(original_spectrograms[index], epsilon)
#             predicted_spectrogram = np.maximum(predicted_spectrograms[index], epsilon)

#             # Calculate SNR for each time-frequency unit
#             snr_matrix = 10 * np.log10(original_spectrogram / (predicted_spectrogram - original_spectrogram + epsilon))

#             # Apply the threshold to identify glimpses
#             glimpse_matrix = (snr_matrix > threshold).astype(int)

#             # Calculate STGI
#             stgi = np.sum(glimpse_matrix) / glimpse_matrix.size
#             stgis.append(stgi)

#         return stgis
    

#     def eveluate_on_random_folds(self, reconstructed_spectrograms, y_test):
#         n_folds = config.num_folds
#         correlations = []
#         stgis = []
#         for index in range(n_folds):
#             indicies = np.random.randint(0, reconstructed_spectrograms.shape[0], size=1000)
#             sample_spectrograms = reconstructed_spectrograms[indicies]
#             y = y_test[indicies]
#             correlation = self.evaluate_fold(sample_spectrograms, y)
#             correlations.append(correlation)
#             stgi = self.calculate_stgi(y, sample_spectrograms)
#             stgis.append(stgi)
        
#         return np.array(correlations), np.array(stgis)


# import os
# import numpy as np
# import scipy.io.wavfile as wavfile
# from scipy.stats import pearsonr
# from sklearn.model_selection import KFold
# from sklearn.decomposition import PCA
# from sklearn.linear_model import LinearRegression
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# import src.reconstructWave as rW
# import src.MelFilterBank as mel
# import src.config as config
# from src.models import NeuroInceptDecoder, FCN, CNN, inceptDecoder, WaveNetDecoder
# # from tensorflow.keras.callbacks import EarlyStopping
# import pandas as pd
# from pathlib import Path
# from scipy.signal import stft
# from tensorflow.keras.optimizers import Adam

# import pdb

# class AudioReconstructor:
#     def __init__(self,  num_random=1000, win_length=0.05, frame_shift=0.01, audio_sr=16000):
#         print("Initializing AudioReconstructor...")
#         self.num_random = num_random
#         self.win_length = win_length
#         self.frame_shift = frame_shift
#         self.audio_sr = audio_sr
#         self.mel_filter_bank = None

#     def create_audio(self, spectrogram):
#         print("Creating audio from spectrogram...")
        
        

#     def evaluate_fold(self,reconstructed_spectrogram, y_test):
#         print("Evaluating fold...")
        
#         correlations = np.zeros(y_test.shape[1])
#         for spec_bin in range(y_test.shape[1]):
#             r, _ = pearsonr(y_test[:, spec_bin], reconstructed_spectrogram[:, spec_bin])
#             correlations[spec_bin] = r
#         return correlations

    

#     def reconstruct(self):
#         print("Starting reconstruction process...")
#         feature_path = config.features_dir
#         result_path = config.results_dir
#         participants = ['sub-%02d' % i for i in range(1, 11)]
        
#         destination = Path(config.current_dir, 'FCN')
#         os.makedirs(destination, exist_ok=True)
#         # early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
#         losses = []
#         mean_correlations = []
#         stgis = []
#         stds_corr = []
#         stds_stgi = []
        
#         for p_idx, participant in enumerate(participants):
#             print(f'Processing participant {participant}...')

#             spectrograms = np.load(os.path.join(feature_path, f'{participant}_spec.npy'))
#             features = np.load(os.path.join(feature_path, f'{participant}_feat.npy'))
            
#             print("Normalizing data...")
#             features = self._normalize_data(features)

#             X, y = features, spectrograms 
#             x_train, x_test, y_train, y_test = train_test_split(X, y)

#             x_train = x_train.reshape(x_train.shape[0], 9, -1)
#             x_test = x_test.reshape(x_test.shape[0], 9, -1)


#             model = FCN(
#                 input_shape=(x_train.shape[1], x_train.shape[2]),
#                 output_shape=y_train.shape[1]
#             )
            
#             self.estimator = model.build_model()
#             self.estimator.compile(
#                 optimizer=Adam(learning_rate=0.0001),
#                 loss='mse'
#             )

#             self.estimator.summary()

#             history = self.estimator.fit(x_train, y_train, 
#                                batch_size=config.batch_size, epochs=config.epochs, 
#                                validation_data=(x_test, y_test)
        
#             )
#             # Save subject-wise spectrograms
#             self.save_spectrograms(destination, features, spectrograms, participant)

#             reconstructed_spectrograms = self.estimator.predict(x_test)

#             correlations, stgi = self.eveluate_on_random_folds(reconstructed_spectrograms, y_test)
            
#             print(f'{participant} has mean coorelation of {np.mean(correlations)}, stgi {np.mean(stgi)}')
            
#             name = Path(destination, participant)
#             np.save(f'{name}_corr.npy', correlations)
#             np.save(f'{name}_stgi.npy', stgi)
            
#             losses.append(history.history['val_loss'][-1])
#             stgis.append(np.mean(np.mean(stgi, axis=1)))
#             mean_correlations.append(np.mean(np.mean(correlations, axis=1)))
#             stds_corr.append(np.std(np.mean(correlations, axis=1)))
#             stds_stgi.append(np.std(np.mean(stgi, axis=1)))
#             history = pd.DataFrame(history.history)
#             history.to_csv(Path(destination, f'{participant}.csv'))
            

#         results = {'participant': participants, 
#                    'MSE': losses, 
#                    'correlations': mean_correlations,
#                    'std_corr': stds_corr,
#                    'stgi': stgis,
#                    'std_stgi': stds_stgi
#         }
#         results = pd.DataFrame(results)
#         # Save evaluation results
#         print("Saving evaluation results...")
#         results.to_csv(Path(destination, 'results.csv'))
    
    
#     def save_spectrograms(self, destination, features, spectrograms, participant):
#         """
#         Save original and predicted spectrograms for each subject.
        
#         Parameters:
#         - destination: Path to save directory
#         - features: Input features
#         - spectrograms: Original spectrograms
#         - participant: Subject identifier (e.g., 'sub-01')
#         """
#         features = features.reshape(features.shape[0], 9, -1)
#         print(f'Saving original and reconstructed spectrograms for {participant} in {destination}')
        
#         predicted = self.estimator.predict(features)
        
#         # Save with subject-specific filenames
#         np.save(Path(destination, f'{participant}_predicted.npy'), predicted)
#         np.save(Path(destination, f'{participant}_original.npy'), spectrograms)

    
    
#     def _normalize_data(self, features):
#         print("Normalizing features using training data statistics...")
#         sclaer = StandardScaler()
#         features = sclaer.fit_transform(features)
#         return features
        
#     def calculate_stgi(self, original_spectrograms, predicted_spectrograms, threshold=0):
#         """
#         Calculate the Spectro-Temporal Glimpsing Index (STGI) for each pair of original and predicted spectrograms.

#         Parameters:
#         - original_spectrograms (np.ndarray): Array of 2D matrices representing original Mel spectrograms (shape: num_samples x time x frequency).
#         - predicted_spectrograms (np.ndarray): Array of 2D matrices representing predicted Mel spectrograms (shape: num_samples x time x frequency).
#         - threshold (float): SNR threshold to determine glimpses. Default is 0 dB.

#         Returns:
#         - stgis (list of floats): List of STGI values for each spectrogram pair.
#         """
#         epsilon = 1e-10
#         num_samples = original_spectrograms.shape[0]
#         stgis = []

#         for index in range(num_samples):
#             # Ensure non-zero values to avoid issues in log computation
#             original_spectrogram = np.maximum(original_spectrograms[index], epsilon)
#             predicted_spectrogram = np.maximum(predicted_spectrograms[index], epsilon)

#             # Calculate SNR for each time-frequency unit
#             snr_matrix = 10 * np.log10(original_spectrogram / (predicted_spectrogram - original_spectrogram + epsilon))

#             # Apply the threshold to identify glimpses
#             glimpse_matrix = (snr_matrix > threshold).astype(int)

#             # Calculate STGI
#             stgi = np.sum(glimpse_matrix) / glimpse_matrix.size
#             stgis.append(stgi)

#         return stgis
    

#     def eveluate_on_random_folds(self, reconstructed_spectrograms, y_test):
#         n_folds = config.num_folds
#         correlations = []
#         stgis = []
#         for index in range(n_folds):
#             indicies = np.random.randint(0, reconstructed_spectrograms.shape[0], size=1000)
#             sample_spectrograms = reconstructed_spectrograms[indicies]
#             y = y_test[indicies]
#             correlation = self.evaluate_fold(sample_spectrograms, y)
#             correlations.append(correlation)
#             stgi = self.calculate_stgi(y, sample_spectrograms)
#             stgis.append(stgi)
        
#         return np.array(correlations), np.array(stgis)
import os
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import src.reconstructWave as rW
import src.MelFilterBank as mel
import src.config as config
from src.models import NeuroInceptDecoder, FCN, CNN, inceptDecoder
from tensorflow.keras.callbacks import EarlyStopping
import pandas as pd
from pathlib import Path
from scipy.signal import stft
from tensorflow.keras.optimizers import Adam

import pdb

class AudioReconstructor:
    def __init__(self,  num_random=1000, win_length=0.05, frame_shift=0.01, audio_sr=16000):
        print("Initializing AudioReconstructor...")
        self.num_random = num_random
        self.win_length = win_length
        self.frame_shift = frame_shift
        self.audio_sr = audio_sr
        self.mel_filter_bank = None

    def create_audio(self, spectrogram):
        print("Creating audio from spectrogram...")
        
        

    def evaluate_fold(self,reconstructed_spectrogram, y_test):
        print("Evaluating fold...")
        
        correlations = np.zeros(y_test.shape[1])
        for spec_bin in range(y_test.shape[1]):
            r, _ = pearsonr(y_test[:, spec_bin], reconstructed_spectrogram[:, spec_bin])
            correlations[spec_bin] = r
        return correlations

    

    def reconstruct(self):
        print("Starting reconstruction process...")
        feature_path = config.features_dir
        result_path = config.results_dir
        participants = ['sub-%02d' % i for i in range(1, 11)]
        
        destination = Path(config.current_dir, 'CNN')
        os.makedirs(destination, exist_ok=True)
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        losses = []
        mean_correlations = []
        stgis = []
        stds_corr = []
        stds_stgi = []
        
        for p_idx, participant in enumerate(participants):
            print(f'Processing participant {participant}...')

            spectrograms = np.load(os.path.join(feature_path, f'{participant}_spec.npy'))
            features = np.load(os.path.join(feature_path, f'{participant}_feat.npy'))
            
            print("Normalizing data...")
            features = self._normalize_data(features)

            X, y = features, spectrograms 
            x_train, x_test, y_train, y_test = train_test_split(X, y)

            x_train = x_train.reshape(x_train.shape[0], 9, -1)
            x_test = x_test.reshape(x_test.shape[0], 9, -1)


            model= CNN(
                input_shape=(x_train.shape[1], x_train.shape[2]),
                output_shape= y_train.shape[1]
            )
            #self.estimator = model.build_model()
            self.estimator = model
            self.estimator.compile(optimizer=Adam(learning_rate=0.0001), loss='mse')
            
            history = self.estimator.fit(x_train, y_train, 
                               batch_size=config.batch_size, epochs=config.epochs, 
                               validation_data=(x_test, y_test), 
                               callbacks=[early_stopping]
            )
            self.save_spectrograms(destination,features, spectrograms)

            reconstructed_spectrograms = self.estimator.predict(x_test)

            correlations, stgi = self.eveluate_on_random_folds(reconstructed_spectrograms, y_test)
            
            print(f'{participant} has mean coorelation of {np.mean(correlations)}, stgi {np.mean(stgi)}')
            
            name = Path(destination, participant)
            np.save(f'{name}_corr.npy', correlations)
            np.save(f'{name}_stgi.npy', stgi)
            
            losses.append(history.history['val_loss'][-1])
            stgis.append(np.mean(np.mean(stgi, axis=1)))
            mean_correlations.append(np.mean(np.mean(correlations, axis=1)))
            stds_corr.append(np.std(np.mean(correlations, axis=1)))
            stds_stgi.append(np.std(np.mean(stgi, axis=1)))
            history = pd.DataFrame(history.history)
            history.to_csv(Path(destination, f'{participant}.csv'))
            

        results = {'participant': participants, 
                   'MSE': losses, 
                   'correlations': mean_correlations,
                   'std_corr': stds_corr,
                   'stgi': stgis,
                   'std_stgi': stds_stgi
        }
        results = pd.DataFrame(results)
        # Save evaluation results
        print("Saving evaluation results...")
        results.to_csv(Path(destination, 'results.csv'))
    
    
    def save_spectrograms(self,destination,  features, spectrograms):
        features = features.reshape(features.shape[0], 9, -1)
        #destination = Path(config.current_dir, 'Reconstructed')
        #os.makedirs(destination, exist_ok=True)
        print('Saving original and reconstructed in ', destination)
        predicted = self.estimator.predict(features)
        np.save(Path(destination, 'predicted.npy'), predicted)
        np.save(Path(destination, 'original.npy'), spectrograms)

    
    
    def _normalize_data(self, features):
        print("Normalizing features using training data statistics...")
        sclaer = StandardScaler()
        features = sclaer.fit_transform(features)
        return features
        
    def calculate_stgi(self, original_spectrograms, predicted_spectrograms, threshold=0):
        """
        Calculate the Spectro-Temporal Glimpsing Index (STGI) for each pair of original and predicted spectrograms.

        Parameters:
        - original_spectrograms (np.ndarray): Array of 2D matrices representing original Mel spectrograms (shape: num_samples x time x frequency).
        - predicted_spectrograms (np.ndarray): Array of 2D matrices representing predicted Mel spectrograms (shape: num_samples x time x frequency).
        - threshold (float): SNR threshold to determine glimpses. Default is 0 dB.

        Returns:
        - stgis (list of floats): List of STGI values for each spectrogram pair.
        """
        epsilon = 1e-10
        num_samples = original_spectrograms.shape[0]
        stgis = []

        for index in range(num_samples):
            # Ensure non-zero values to avoid issues in log computation
            original_spectrogram = np.maximum(original_spectrograms[index], epsilon)
            predicted_spectrogram = np.maximum(predicted_spectrograms[index], epsilon)

            # Calculate SNR for each time-frequency unit
            snr_matrix = 10 * np.log10(original_spectrogram / (predicted_spectrogram - original_spectrogram + epsilon))

            # Apply the threshold to identify glimpses
            glimpse_matrix = (snr_matrix > threshold).astype(int)

            # Calculate STGI
            stgi = np.sum(glimpse_matrix) / glimpse_matrix.size
            stgis.append(stgi)

        return stgis
    

    def eveluate_on_random_folds(self, reconstructed_spectrograms, y_test):
        n_folds = config.num_folds
        correlations = []
        stgis = []
        for index in range(n_folds):
            indicies = np.random.randint(0, reconstructed_spectrograms.shape[0], size=1000)
            sample_spectrograms = reconstructed_spectrograms[indicies]
            y = y_test[indicies]
            correlation = self.evaluate_fold(sample_spectrograms, y)
            correlations.append(correlation)
            stgi = self.calculate_stgi(y, sample_spectrograms)
            stgis.append(stgi)
        
        return np.array(correlations), np.array(stgis)
'''

import os
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import src.reconstructWave as rW
import src.MelFilterBank as mel
import src.config as config
from src.models import NeuroInceptDecoder, FCN, CNN, inceptDecoder
from tensorflow.keras.callbacks import EarlyStopping
import pandas as pd
from pathlib import Path
from scipy.signal import stft
from tensorflow.keras.optimizers import Adam

import pdb

class AudioReconstructor:
    def __init__(self,  num_random=1000, win_length=0.05, frame_shift=0.01, audio_sr=16000):
        print("Initializing AudioReconstructor...")
        self.num_random = num_random
        self.win_length = win_length
        self.frame_shift = frame_shift
        self.audio_sr = audio_sr
        self.mel_filter_bank = None

    def create_audio(self, spectrogram):
        print("Creating audio from spectrogram...")
        
        

    def evaluate_fold(self,reconstructed_spectrogram, y_test):
        print("Evaluating fold...")
        
        correlations = np.zeros(y_test.shape[1])
        for spec_bin in range(y_test.shape[1]):
            r, _ = pearsonr(y_test[:, spec_bin], reconstructed_spectrogram[:, spec_bin])
            correlations[spec_bin] = r
        return correlations

    

    def reconstruct(self):
        print("Starting reconstruction process...")
        feature_path = config.features_dir
        result_path = config.results_dir
        participants = ['sub-%02d' % i for i in range(1, 11)]
        
        destination = Path(config.current_dir, 'LinearRegression')
        os.makedirs(destination, exist_ok=True)
        
        losses = []
        mean_correlations = []
        stgis = []
        stds_corr = []
        stds_stgi = []
        
        for p_idx, participant in enumerate(participants):
            print(f'Processing participant {participant}...')

            spectrograms = np.load(os.path.join(feature_path, f'{participant}_spec.npy'))
            features = np.load(os.path.join(feature_path, f'{participant}_feat.npy'))
            
            print("Normalizing data...")
            features = self._normalize_data(features)

            X, y = features, spectrograms 
            x_train, x_test, y_train, y_test = train_test_split(X, y)

            # Flatten the features for Linear Regression (it doesn't need 3D input)
            # Linear Regression expects 2D: (samples, features)
            if len(x_train.shape) > 2:
                x_train_flat = x_train.reshape(x_train.shape[0], -1)
                x_test_flat = x_test.reshape(x_test.shape[0], -1)
            else:
                x_train_flat = x_train
                x_test_flat = x_test

            # Initialize Linear Regression model
            print("Training Linear Regression model...")
            self.estimator = LinearRegression()
            
            # Fit the model
            self.estimator.fit(x_train_flat, y_train)
            
            # Calculate training loss (MSE)
            y_train_pred = self.estimator.predict(x_train_flat)
            train_loss = np.mean((y_train - y_train_pred) ** 2)
            
            # Calculate validation loss (MSE)
            y_test_pred = self.estimator.predict(x_test_flat)
            val_loss = np.mean((y_test - y_test_pred) ** 2)
            
            print(f"Training MSE: {train_loss:.4f}, Validation MSE: {val_loss:.4f}")
            
            # Save spectrograms (need to reshape features back for prediction)
            self.save_spectrograms(destination, features, spectrograms, participant)

            reconstructed_spectrograms = y_test_pred

            correlations, stgi = self.eveluate_on_random_folds(reconstructed_spectrograms, y_test)
            
            print(f'{participant} has mean coorelation of {np.mean(correlations)}, stgi {np.mean(stgi)}')
            
            name = Path(destination, participant)
            np.save(f'{name}_corr.npy', correlations)
            np.save(f'{name}_stgi.npy', stgi)
            
            # Create history dataframe to match the original format
            history_dict = {
                'loss': [train_loss],
                'val_loss': [val_loss]
            }
            
            losses.append(val_loss)
            stgis.append(np.mean(np.mean(stgi, axis=1)))
            mean_correlations.append(np.mean(np.mean(correlations, axis=1)))
            stds_corr.append(np.std(np.mean(correlations, axis=1)))
            stds_stgi.append(np.std(np.mean(stgi, axis=1)))
            
            history = pd.DataFrame(history_dict)
            history.to_csv(Path(destination, f'{participant}.csv'))
            

        results = {'participant': participants, 
                   'MSE': losses, 
                   'correlations': mean_correlations,
                   'std_corr': stds_corr,
                   'stgi': stgis,
                   'std_stgi': stds_stgi
        }
        results = pd.DataFrame(results)
        # Save evaluation results
        print("Saving evaluation results...")
        results.to_csv(Path(destination, 'results.csv'))
    
    
    def save_spectrograms(self, destination, features, spectrograms, participant):
        """
        Save original and predicted spectrograms for each subject.
        
        Parameters:
        - destination: Path to save directory
        - features: Input features
        - spectrograms: Original spectrograms
        - participant: Subject identifier (e.g., 'sub-01')
        """
        # Flatten features for Linear Regression prediction
        if len(features.shape) > 2:
            features_flat = features.reshape(features.shape[0], -1)
        else:
            features_flat = features
            
        print(f'Saving original and reconstructed spectrograms for {participant} in {destination}')
        
        predicted = self.estimator.predict(features_flat)
        
        # Save with subject-specific filenames
        np.save(Path(destination, f'{participant}_predicted.npy'), predicted)
        np.save(Path(destination, f'{participant}_original.npy'), spectrograms)

    
    
    def _normalize_data(self, features):
        print("Normalizing features using training data statistics...")
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        return features
        
    def calculate_stgi(self, original_spectrograms, predicted_spectrograms, threshold=0):
        """
        Calculate the Spectro-Temporal Glimpsing Index (STGI) for each pair of original and predicted spectrograms.

        Parameters:
        - original_spectrograms (np.ndarray): Array of 2D matrices representing original Mel spectrograms (shape: num_samples x time x frequency).
        - predicted_spectrograms (np.ndarray): Array of 2D matrices representing predicted Mel spectrograms (shape: num_samples x time x frequency).
        - threshold (float): SNR threshold to determine glimpses. Default is 0 dB.

        Returns:
        - stgis (list of floats): List of STGI values for each spectrogram pair.
        """
        epsilon = 1e-10
        num_samples = original_spectrograms.shape[0]
        stgis = []

        for index in range(num_samples):
            # Ensure non-zero values to avoid issues in log computation
            original_spectrogram = np.maximum(original_spectrograms[index], epsilon)
            predicted_spectrogram = np.maximum(predicted_spectrograms[index], epsilon)

            # Calculate SNR for each time-frequency unit
            snr_matrix = 10 * np.log10(original_spectrogram / (predicted_spectrogram - original_spectrogram + epsilon))

            # Apply the threshold to identify glimpses
            glimpse_matrix = (snr_matrix > threshold).astype(int)

            # Calculate STGI
            stgi = np.sum(glimpse_matrix) / glimpse_matrix.size
            stgis.append(stgi)

        return stgis
    

    def eveluate_on_random_folds(self, reconstructed_spectrograms, y_test):
        n_folds = config.num_folds
        correlations = []
        stgis = []
        for index in range(n_folds):
            indicies = np.random.randint(0, reconstructed_spectrograms.shape[0], size=1000)
            sample_spectrograms = reconstructed_spectrograms[indicies]
            y = y_test[indicies]
            correlation = self.evaluate_fold(sample_spectrograms, y)
            correlations.append(correlation)
            stgi = self.calculate_stgi(y, sample_spectrograms)
            stgis.append(stgi)
        
        return np.array(correlations), np.array(stgis)
'''