# CLAUDE.md - AI Assistant Guide for Multimodal Video Classification Thesis

## Project Overview

This is a **deep learning research project (thesis)** focused on **multimodal video classification** using a combination of 3D Convolutional Neural Networks (3D CNN) for visual features and Long Short-Term Memory networks (LSTM) for audio features extracted from video files.

**Project Goal**: Classify videos into 5 categories using both visual (video frames) and audio (Mel-spectrograms) information through late fusion of deep learning models.

**Primary Language**: Python (with Chinese comments in code)

**Main Framework**: PyTorch

## Repository Structure

```
/home/user/thesis/
├── 230202__img_classify/          # Legacy model implementations directory
│   ├── 3dcnn_23020201.py          # 3D CNN standalone implementation
│   ├── 2dcnn_23020201.py          # 2D CNN implementation
│   ├── clip_lstm_23020201.py      # CLIP + LSTM implementation
│   ├── opensmile_23020201.py      # OpenSMILE audio features
│   ├── mel_23020201.py            # Mel-spectrogram only model
│   ├── resnet_23020201.py         # ResNet implementation
│   └── wav2vec_23020201.py        # Wav2Vec audio model
├── 3dcnn_melspec.py               # Main multimodal training script
├── combine.py                     # Alternative combined model training script
├── model.py                       # Empty (placeholder or legacy)
├── simple_tokenizer.py            # BPE tokenizer (likely from CLIP)
├── test.py                        # Testing/inference script
└── __init__.py                    # Package initialization
```

## Codebase Architecture

### Core Components

#### 1. **Multimodal Architecture** (3dcnn_melspec.py, combine.py)

The main architecture consists of three components:

- **3D CNN Encoder** (`CNN3D` class)
  - Processes video frame sequences (temporal + spatial)
  - Input: (batch, 1, time_frames, height, width)
  - Default: 30 frames @ 256x256 pixels
  - Architecture: 2 Conv3D layers + BatchNorm + Dropout + FC layers
  - Output: 256-dimensional feature vector

- **LSTM Decoder** (`LSTM` class)
  - Processes audio Mel-spectrograms
  - Input: Mel-spectrogram with shape (128, 475)
  - Architecture: 3-layer LSTM + FC layers
  - Output: 256-dimensional feature vector

- **Fusion Classifier** (`Classifier` class)
  - Concatenates CNN and LSTM outputs (512-dim total)
  - Simple 2-layer fully connected network
  - Output: 5 class predictions

#### 2. **Data Pipeline** (`Dataset_Vedio_MelSpec` class)

- **Video Processing**:
  - Reads video files using OpenCV
  - Extracts frames with skip sampling (every 20th frame by default)
  - Center crops and resizes to 256x256
  - Converts to grayscale
  - Normalizes with mean=0.5, std=0.5

- **Audio Processing**:
  - Extracts audio using librosa
  - Computes Mel-spectrogram features
  - Shape: (128, 475) - 128 mel bands, 475 time steps

#### 3. **Training Workflow**

- **Data Split**: 90% train, 10% validation (random_state=2)
- **Training Modes**:
  1. **From Scratch**: Train all three components jointly
  2. **Pretrained**: Load pretrained CNN and LSTM, only train fusion classifier

- **Metrics**: Accuracy, Balanced Accuracy, Macro F1, Weighted F1
- **Loss**: Cross-entropy
- **Optimizer**: Adam (lr=1e-4)

### Key Hyperparameters

```python
# Data
img_x, img_y = 256, 256         # Image dimensions
max_frames = 30                  # Frames per video
skip = 20                        # Frame sampling rate

# 3D CNN
fc_hidden1 = 256
fc_hidden2 = 256
dropout = 0.0
ch1, ch2 = 32, 48               # Conv channels

# LSTM
RNN_hidden_layers = 3
RNN_hidden_nodes = 512
RNN_FC_dim = 256
input_size = 475                 # Mel-spec time dimension

# Classifier
input_dim = 512                  # Concatenated features

# Training
k = 5                           # Number of classes
epochs = 100 (or 50)
batch_size = 30
learning_rate = 1e-4
```

### Data Organization

Expected data directory structure:
```
./original/
├── class_0/  (labeled 9-10)
├── class_1/  (labeled 5-6)
├── class_2/  (labeled 1-2)
├── class_3/  (labeled 7-8)
└── class_4/  (labeled 3-4)
```

## Technology Stack

### Core Dependencies

- **Deep Learning**: PyTorch, TensorFlow/Keras
- **Computer Vision**: OpenCV (cv2), PIL, imageio, imutils
- **Audio Processing**: librosa, torchaudio
- **Scientific Computing**: NumPy, pandas
- **Machine Learning**: scikit-learn
- **Text Processing**: ftfy, regex (for BPE tokenizer)
- **Visualization**: matplotlib

### GPU Support

- Supports multi-GPU training via `nn.DataParallel`
- CUDA-enabled by default if available
- Configurable num_workers for data loading

## Development Workflows

### Training a Model from Scratch

1. **Prepare Data**: Place videos in `./original/` organized by class folders
2. **Run Training**:
   ```python
   python 3dcnn_melspec.py  # or combine.py
   ```
3. **Monitor Progress**: Check console logs for epoch metrics
4. **Checkpoints**: Models saved every 10 epochs to `./combinemodel/` (or `./onlytrainconnect/`)
5. **Results**: Training/validation metrics saved as `.npy` files

### Using Pretrained Models

The code includes a second training phase that:
1. Loads pretrained 3D CNN from `./3dcnnmodel/3dcnn_epoch41.pth`
2. Loads pretrained LSTM from `./melmodel2/rnn_decoder_epoch100.pth` (or epoch40)
3. Replaces final classification layers with Identity
4. Trains only the fusion classifier

### Model Checkpointing

Saved models include:
- `cnn_encoder_epoch{N}.pth`
- `rnn_decoder_epoch{N}.pth`
- `classifier_epoch{N}.pth` (or `classifier_with_pretrained_epoch{N}.pth`)
- `optimizer_epoch{N}.pth`

### Inference/Testing

Use `test.py` for model evaluation (check file for specific implementation).

## Key Conventions for AI Assistants

### Code Style

1. **Language**: Chinese comments are prevalent - be prepared to read/write both English and Chinese
2. **Naming**: Mix of English variables and Chinese comments
3. **Typo Alert**: "vedio" is consistently used instead of "video" throughout the codebase

### Common Patterns

1. **Model Initialization**:
   - All models inherit from `nn.Module`
   - Use `load_pretrain` flag to control whether to add final classification layer

2. **Training Loop**:
   - Separate `train()` and `validation()` functions
   - Manual tracking of losses and scores
   - Periodic model saving based on epoch number

3. **Data Loading**:
   - Custom Dataset class inheriting from `torch.utils.data.Dataset`
   - Implements `__len__`, `__getitem__`, custom read functions

4. **GPU Handling**:
   ```python
   use_cuda = torch.cuda.is_available()
   device = torch.device("cuda" if use_cuda else "cpu")
   model.to(device)
   ```

### File Organization Best Practices

1. **Model Directories**: Create separate directories for each model type:
   - `./3dcnnmodel/` - 3D CNN checkpoints
   - `./melmodel2/` - LSTM/audio model checkpoints
   - `./combinemodel/` - Combined model checkpoints

2. **Results**: Save metrics as NumPy arrays:
   - `*_training_losses.npy`
   - `*_training_scores.npy`
   - `*_test_loss.npy`
   - `*_test_score.npy`

3. **Logs**: Text files for validation results:
   - `combine.txt` (3dcnn_melspec.py)
   - `connectonly.txt` (combine.py)

### Common Tasks

#### Adding a New Model Component

1. Define class inheriting from `nn.Module`
2. Implement `__init__()` with layer definitions
3. Implement `forward()` for forward pass
4. Add to model list in train/validation functions
5. Include parameters in optimizer

#### Modifying Hyperparameters

Key locations:
- Lines 291-310 (combine.py) or 291-311 (3dcnn_melspec.py)
- Adjust based on GPU memory constraints
- Consider data dimensions when changing image/frame sizes

#### Debugging Data Loading

- Check `data_dir` path (line 165)
- Verify video file formats are supported by OpenCV
- Check audio extraction with librosa
- Validate label assignment logic (lines 170-177)

#### Handling Multi-GPU Training

- Code includes DataParallel wrapper for LSTM (lines 460-462)
- Can extend to other models similarly
- Adjust `num_workers` in DataLoader params based on CPU cores

### Critical Notes

1. **Data Path**: Hardcoded to `./original` - update before running
2. **Model Paths**: Hardcoded in pretrained loading section - verify paths exist
3. **Memory**: 30 frames @ 256x256 with batch_size=30 requires significant GPU memory
4. **Frame Sampling**: Skip rate of 20 means 1 frame per 20 frames - adjust for different video lengths
5. **Audio Sync**: Mel-spectrogram dimensions must match LSTM input_size (475)

### Testing Checklist

Before running:
- [ ] Data directory exists and is populated
- [ ] GPU memory sufficient for batch size
- [ ] Output directories exist (or will be created)
- [ ] Pretrained model paths valid (if using pretrained mode)
- [ ] Dependencies installed

### Potential Issues

1. **CUDA Out of Memory**: Reduce batch_size or max_frames or img_x/img_y
2. **File Not Found**: Check data_dir and model paths
3. **Dimension Mismatch**: Verify Mel-spectrogram shape matches input_size
4. **Label Indexing**: Current logic starts at -1 for first class (line 174)

## Experimental Variants

The `230202__img_classify/` directory contains several experimental approaches:

- **3dcnn_23020201.py**: 3D CNN only
- **2dcnn_23020201.py**: 2D CNN (likely per-frame)
- **clip_lstm_23020201.py**: CLIP embeddings + LSTM
- **opensmile_23020201.py**: OpenSMILE audio features
- **mel_23020201.py**: Mel-spectrogram only
- **resnet_23020201.py**: ResNet backbone
- **wav2vec_23020201.py**: Wav2Vec 2.0 audio features

These appear to be dated implementations (2023-02-02) for comparison experiments.

## Git Workflow

**Current Branch**: `claude/claude-md-mi4vcwdp8o0j58qc-01Gu1PpNGrKxjp8uJjJw2oKC`

**Standard Workflow**:
1. Make changes on the claude branch
2. Commit with descriptive messages
3. Push to remote: `git push -u origin <branch-name>`

## Questions to Ask the User

When working on this codebase, consider asking:

1. **Data**: "Where is the video dataset located? Should I update the data_dir path?"
2. **Goal**: "Are you training from scratch or fine-tuning pretrained models?"
3. **Resources**: "What GPU resources are available? Should I adjust batch size?"
4. **Metrics**: "Which evaluation metric is most important for this task?"
5. **Experiments**: "Should I use any of the alternative models in 230202__img_classify/?"

## Additional Context

This appears to be a thesis project exploring multimodal learning for video classification. The approach of late fusion (combining features from separate visual and audio encoders) is a common strategy in multimodal learning. The codebase is well-structured for experimentation with different model architectures and training strategies.

The project demonstrates good research practices with:
- Multiple baseline implementations
- Comprehensive metrics tracking
- Support for transfer learning
- Reproducible train/test splits

---

**Last Updated**: 2025-11-18
**AI Assistant**: Claude Code
**Purpose**: Guide AI assistants in understanding and working with this multimodal video classification codebase
