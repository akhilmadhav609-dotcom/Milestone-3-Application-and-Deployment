import json
import hashlib
import io
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
import torchaudio

# Recreate the training architecture.
def build_model():
    return nn.Sequential(
        nn.Conv2d(1,16,3,stride=2,padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(), nn.Linear(64,64), nn.ReLU(), nn.Dropout(.30), nn.Linear(64,8))

class InputError(ValueError):
    pass

class Predictor:
    # Load the exported CPU weights and training statistics.
    def __init__(self, directory):
        root = Path(directory)
        self.config = json.loads((root/'config.json').read_text())
        self.genres = json.loads((root/'labels.json').read_text())
        manifest = json.loads((root/'manifest.json').read_text())
        for name in ('model_weights.pt','training_normalisation.npz','config.json','labels.json'):
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest[name]:
                raise RuntimeError(f'Artifact checksum mismatch: {name}')
        if len(self.genres) != 8 or self.config['genres'] != self.genres:
            raise RuntimeError('Invalid label configuration.')
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = build_model().cpu()
        self.model.load_state_dict(torch.load(root/'model_weights.pt', map_location='cpu', weights_only=True))
        self.model.eval()
        with np.load(root/'training_normalisation.npz', allow_pickle=False) as stats:
            mean, std = stats['mean'], stats['std']
        if mean.shape != (64,) or std.shape != (64,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise RuntimeError('Invalid normalisation statistics.')
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1,1,64,1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1,1,64,1)
        a = self.config['audio']
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=a['sample_rate'], n_fft=a['n_fft'],
            hop_length=a['hop_length'], n_mels=a['n_mels'], norm='slaney', mel_scale=a['mel_scale'],
            power=2.0, center=True, pad_mode='reflect')

    # Convert raw or pooled spectrograms into training-format windows.
    def prepare_features(self, arr):
        arr = np.asarray(arr)
        if arr.ndim != 3 or not 1 <= len(arr) <= 64 or arr.shape[1:] not in ((128,300),(64,60)):
            raise InputError('Feature file must have shape (N,128,300) or (N,64,60), with 1–64 windows.')
        if arr.dtype.kind not in 'fiu' or not np.isfinite(arr).all() or np.max(np.abs(arr.astype(np.float64))) > 65000:
            raise InputError('Invalid spectrogram values.')
        if arr.shape[1:] == (128,300):
            arr = arr.astype(np.float32).reshape(len(arr),64,2,60,5).mean(axis=(2,4))
        return arr.astype(np.float16).astype(np.float32)

    # Decode the first 30 seconds and extract overlapping log-mel windows.
    def audio_features(self, data):
        a = self.config['audio']
        try:
            with sf.SoundFile(io.BytesIO(data)) as f:
                rate = f.samplerate
                if not 8000 <= rate <= 192000 or not 1 <= f.channels <= 8:
                    raise InputError('Unsupported sample rate or channel count.')
                y = f.read(frames=rate*a['max_seconds'], dtype='float32', always_2d=True).mean(axis=1)
        except (RuntimeError, OSError, ValueError) as exc:
            if isinstance(exc, InputError):
                raise
            raise InputError('Audio cannot be decoded.') from exc
        if len(y) < rate*a['segment_seconds'] or not np.isfinite(y).all():
            raise InputError('Audio must contain at least three seconds of valid samples.')
        wave = torch.from_numpy(y)
        if rate != a['sample_rate']:
            wave = torchaudio.functional.resample(wave, rate, a['sample_rate'])
        n = a['sample_rate']*a['segment_seconds']
        hop = a['sample_rate']*a['stride_seconds']
        if len(wave) < n:
            raise InputError('Audio is shorter than three seconds after resampling.')
        windows = wave.unfold(0, n, int(hop))
        windows = windows[windows.square().mean(dim=1).sqrt() >= a['silence_rms']]
        if not len(windows):
            raise InputError('Audio is silent or too quiet.')
        with torch.inference_mode():
            raw = (self.mel(windows)+a['log_epsilon']).log()[..., :a['target_frames']].numpy()
        return self.prepare_features(raw)

    # Average window probabilities at track level.
    def probabilities(self, features):
        x = self.prepare_features(features)
        with torch.inference_mode():
            p = self.model((torch.from_numpy(x).unsqueeze(1)-self.mean)/self.std).softmax(dim=1).numpy()
        return p.mean(axis=0, dtype=np.float64)

    # Validate file type and measure complete CPU inference.
    def predict(self, filename, data):
        start = time.perf_counter()
        if not filename or not data:
            raise InputError('Please choose a non-empty audio or feature file.')
        suffix = Path(filename).suffix.lower()
        if suffix == '.npy':
            try:
                stream = io.BytesIO(data)
                version = np.lib.format.read_magic(stream)
                if version == (1,0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2,0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError('Unsupported feature format.')
                if len(shape) != 3 or not 1 <= shape[0] <= 64 or shape[1:] not in ((128,300),(64,60)) or dtype.kind not in 'fiu' or dtype.itemsize > 8:
                    raise ValueError('Invalid feature header.')
                arr = np.load(io.BytesIO(data), allow_pickle=False)
            except (ValueError, EOFError, OSError, TypeError) as exc:
                raise InputError('Invalid NumPy spectrogram file.') from exc
            features = self.prepare_features(arr)
        elif suffix in ('.wav','.mp3','.flac','.ogg'):
            features = self.audio_features(data)
        else:
            raise InputError('Unsupported file type. Choose WAV, MP3, FLAC, OGG or NPY.')
        p = self.probabilities(features)
        label = int(p.argmax())
        return {'filename':Path(filename).name,'genre':self.genres[label], 'confidence':float(p[label]),
                'probabilities':dict(zip(self.genres,map(float,p))), 'windows':len(features),
                'input_type':'features' if suffix=='.npy' else 'audio', 'cpu_ms':(time.perf_counter()-start)*1000}
