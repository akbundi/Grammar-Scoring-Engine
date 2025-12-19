import pandas as pd
import numpy as np
from pathlib import Path
import wave
import struct
import warnings
warnings.filterwarnings('ignore')

print("=== AUDIO FEATURE EXTRACTION ===\n")
print("Extracting audio features using native Python libraries...")

def extract_features_from_audio(audio_path):
    """
    Extract audio features using wave module (no external audio libraries needed)
    """
    try:
        with wave.open(str(audio_path), 'rb') as wav_file:
            # Get basic properties
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            framerate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            
            # Read audio data
            audio_data = wav_file.readframes(n_frames)
            
            # Convert to numpy array
            if sample_width == 1:
                dtype = np.uint8
                audio_array = np.frombuffer(audio_data, dtype=dtype)
                audio_array = (audio_array.astype(np.float32) - 128) / 128.0
            elif sample_width == 2:
                dtype = np.int16
                audio_array = np.frombuffer(audio_data, dtype=dtype)
                audio_array = audio_array.astype(np.float32) / 32768.0
            else:
                return None
            
            # Handle stereo
            if n_channels == 2:
                audio_array = audio_array.reshape(-1, 2)
                audio_array = np.mean(audio_array, axis=1)
            
            features = {}
            
            # 1. Duration
            duration = n_frames / framerate
            features['duration'] = duration
            
            # 2. Sample rate
            features['sample_rate'] = framerate
            
            # 3. Mean amplitude
            features['mean_amplitude'] = np.mean(np.abs(audio_array))
            features['std_amplitude'] = np.std(audio_array)
            features['max_amplitude'] = np.max(np.abs(audio_array))
            
            # 4. Zero crossing rate (temporal feature)
            zero_crossings = np.sum(np.abs(np.diff(np.sign(audio_array)))) / 2
            features['zero_crossing_rate'] = zero_crossings / len(audio_array)
            
            # 5. Energy-based features
            energy = np.sum(audio_array ** 2)
            features['energy'] = energy
            features['energy_per_second'] = energy / duration if duration > 0 else 0
            
            # 6. Simple spectral features via FFT
            fft = np.fft.fft(audio_array[:min(len(audio_array), 100000)])
            magnitude = np.abs(fft)
            
            features['spectral_mean'] = np.mean(magnitude)
            features['spectral_std'] = np.std(magnitude)
            features['spectral_max'] = np.max(magnitude)
            
            # 7. Silence detection (low amplitude periods)
            silence_threshold = 0.01
            silence_ratio = np.sum(np.abs(audio_array) < silence_threshold) / len(audio_array)
            features['silence_ratio'] = silence_ratio
            
            # 8. Dynamic range
            features['dynamic_range'] = np.max(audio_array) - np.min(audio_array)
            
            # 9. RMS (Root Mean Square) energy
            features['rms_energy'] = np.sqrt(np.mean(audio_array ** 2))
            
            # 10. Temporal statistics on signal envelope
            window_size = int(0.02 * framerate)  # 20ms windows
            if window_size > 0:
                n_windows = len(audio_array) // window_size
                windowed_energy = []
                for i in range(n_windows):
                    window = audio_array[i*window_size:(i+1)*window_size]
                    windowed_energy.append(np.mean(window ** 2))
                
                if windowed_energy:
                    features['temporal_energy_mean'] = np.mean(windowed_energy)
                    features['temporal_energy_std'] = np.std(windowed_energy)
                else:
                    features['temporal_energy_mean'] = 0
                    features['temporal_energy_std'] = 0
            
            return features
    
    except Exception as e:
        print(f"Error processing {audio_path.name}: {str(e)}")
        return None

# Extract features for training data
print("Processing training audio files...")
train_features_list = []
processed_count = 0
error_count = 0

for idx, row in train_df.iterrows():
    filename = row['filename']
    audio_path = Path(f'audios/train/{filename}.wav')
    
    if audio_path.exists():
        features = extract_features_from_audio(audio_path)
        if features is not None:
            features['filename'] = filename
            features['mos'] = row['label']
            train_features_list.append(features)
            processed_count += 1
        else:
            error_count += 1
    else:
        error_count += 1
    
    if (idx + 1) % 100 == 0:
        print(f"  Processed {idx + 1}/{len(train_df)} files...")

train_features_df = pd.DataFrame(train_features_list)

print(f"\n✓ Training features extracted: {processed_count} successful, {error_count} errors")
print(f"✓ Feature matrix shape: {train_features_df.shape}")
print(f"✓ Features per sample: {train_features_df.shape[1] - 2}")

# Extract features for test data
print("\nProcessing test audio files...")
test_features_list = []
test_processed_count = 0
test_error_count = 0

for idx, row in test_df.iterrows():
    filename = row['filename']
    audio_path = Path(f'audios/test/{filename}.wav')
    
    if audio_path.exists():
        features = extract_features_from_audio(audio_path)
        if features is not None:
            features['filename'] = filename
            test_features_list.append(features)
            test_processed_count += 1
        else:
            test_error_count += 1
    else:
        test_error_count += 1
    
    if (idx + 1) % 100 == 0:
        print(f"  Processed {idx + 1}/{len(test_df)} files...")

test_features_df = pd.DataFrame(test_features_list)

print(f"\n✓ Test features extracted: {test_processed_count} successful, {test_error_count} errors")
print(f"✓ Test feature matrix shape: {test_features_df.shape}")

# Display feature statistics
print(f"\n=== FEATURE STATISTICS ===")
feature_cols = [col for col in train_features_df.columns if col not in ['filename', 'mos']]
print(train_features_df[feature_cols].describe())

print(f"\n✓ Feature extraction complete!")
print(f"✓ Total features: {len(feature_cols)}")
print(f"✓ Training samples: {len(train_features_df)}")
print(f"✓ Test samples: {len(test_features_df)}")
