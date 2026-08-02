This project is based on previous independent research done by me on Neural Cellular Automata (NCA). All training code is written from scratch based on my previous learning from experimentation. 
# Timeline
## Day 1 
- Setting up the development environment and creating the basic project structure.
- Writing the training code, with a focus being on clearer image generation. 
- Switch training code to be trained on RGBA instead of simple RGB for better clarity, and use L1 loss instead of MSE loss for better image clarity.
- Download emoji from emojipedia that will be used as the targets during training
- Write the code for converting the .png files into RGBA tensors that 
- Start training the model. Overnight run on kaggle

## Day 2
 - Turns out, the overnight run was accidentally using CPU instead of GPU, started retraining the model.
 - Planed out the Ui of the HTML to demo the model
 - Model training completed, 2 out of the 25 images are completely distorted. 
 - Designed a new architecture using broadcasting seed with alpha channel used as spark to start the NCA
 - Read Growing Neural Cellular Automata paper again to see his implementation of an alive mask to prevent sudden spontaneous explosion of colors
 - Implement the new architecture and retrain the model.
 - Wrote html code for demo of the model. decoupled inference and demo so for testing the current weights can be used

## Day 3
 - Model trained, js onnx created for runtime inference and nca_inference.js updated to match new weight and training architectural changes
 - Scripted and edited video for demo of the model.
# Neural Cellular Automata with Factored Conditioning & Regeneration

## Overview

Implementation of a factored Neural Cellular Automata architecture that learns 25 distinct morphogenetic targets (5 classes × 5 style variants) using a single shared weight matrix with combinatorial embedding conditioning. Includes a real-time browser demo with engineered self-healing behavior.

## Training Architecture

### Factored Conditioning Design

Rather than training 25 separate models, we use **factored embeddings**:

```python
class_embed = nn.Embedding(5, 32)    # 5 semantic classes (apple, fire, star, warning, heart)
variant_embed = nn.Embedding(5, 32)  # 5 style variants (Apple, Samsung, Microsoft, WhatsApp, Facebook)
```

**Seed Construction**: `seed = concat(class_embed[c], variant_embed[v])` → 64-dimensional conditioning vector

**Benefits**:
- Single weight matrix learns shared morphogenetic dynamics
- Combinatorial generalization (interpolation between classes/variants)
- 10 learnable parameters control 25 distinct outputs
- Reduced parameter count vs. 25 independent models

### Network Architecture

```
Input:  [1, 192, 40, 40]
        ├─ [0:128]   state channels (RGBA + hidden)
        └─ [128:192] static conditioning channels

Conv1:  192 → 256, k=3, p=1, ReLU
Conv2:  256 → 256, k=1, ReLU  
Conv3:  256 → 128, k=1, no activation (allows negative corrections)

Update: state[t+1] = state[t] + conv3_output * 0.1
```

**Design rationale**: 
- 7×7 effective receptive field via stacked 3x3 convolutions while maintaining NCA locality constraint
- 256-channel --> 128-channel bottleneck creates information compression/expansion
- Zero-initialized final layer ensures stable early training

### Training Dynamics

#### Alive Masking
```python
alpha = grid[:, 3:4, :, :]
alive_mask = F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > 0.1
update = update * alive_mask
```

**Critical for stable growth**: Prevents unconstrained background drift during long rollouts (140-180 steps). Only cells with alive neighbors can receive updates.

#### Seed Broadcasting + Sparking
```python
# Broadcast embeddings across entire grid (not just center pixel)
grid[0, 128:192, :, :] = seed.view(64, 1, 1)

# Alpha spark at center to initiate growth
grid[0, 3, 20, 20] = 1.0
```

**Broadcasting rationale**: Global conditioning information accessible everywhere, enables class/variant-specific growth patterns regardless of spatial location.

#### Loss & Optimization
- **L1 loss** (not MSE): More forgiving of sharp edges, allows risk-taking during growth
- **Random rollout length**: [140, 180] steps prevents overfitting to specific timesteps
- **Gradient clipping**: Norm 1.0, essential for stability in long rollouts
- **Learning rate**: 1e-4, conservative due to alive masking sensitivity

## Regeneration Engineering

### Problem Statement
True damage-conditioned training requires:
1. Combinatorially many damage patterns during training
2. Significantly increased compute (mask during every rollout)
3. Complex curriculum learning for damage → repair mapping

### Engineering Solution
**Insight**: Regeneration IS growth, replayed from the point of injury.

Instead of training explicit damage recovery:
1. Train only clean growth trajectory (seed → target)
2. At inference: Start fresh growth from same seed
3. Reveal growth only in damaged regions via compositing mask
4. Visually identical to "true" regeneration, zero additional training cost

```javascript
// Selective reveal during regrow
if (mask[pixelIdx] === 0) {  // damaged pixel
    canvas.data[i] = growth_frame.data[i];  // reveal fresh growth
}
// Undamaged pixels remain untouched
```

### Real-time Browser Inference

#### ONNX Export & Optimization
- PyTorch → ONNX with forced inline weights (no external .data file)
- Alive masking logic preserved in ONNX computational graph
- WebGL/WASM acceleration via ONNX Runtime Web

#### Interactive Damage Interface
- Click-to-damage: Canvas coordinates → 40×40 grid mapping
- Multi-region damage accumulation
- Visual feedback with damage mode indicators
- Real-time regeneration preview (150 steps @ ~60fps)

## Usage

### Training
```bash
# Ensure alive-masked training script
python training.py

# Expect .pth or unpacked checkpoint format (large models)
```

### Demo Workflow
1. Select class (Apple/Fire/Star/Warning/Heart) + variant style
2. Click "Start Growth" → Watch 150-step morphogenesis
3. "Apply Damage" → Click canvas areas to create custom damage patterns
4. "Regrow" → Selective regeneration of damaged regions

## Technical Innovations

1. **Factored conditioning**: Single model → 25 outputs via combinatorial embeddings
2. **Broadcasting initialization**: Global conditioning + local spark for controllable growth initiation
3. **Engineering-based regeneration**: Achieves self-healing behavior without damage-augmented training
4. **Real-time browser NCA**: ONNX-optimized inference with interactive damage interface

## Files Structure

```
├── train_nca.py              # Main training loop with alive masking
├── export_onnx.py             # PyTorch → ONNX conversion
├── index.html                 # Demo interface
├── nca_inference.js           # ONNX Runtime Web integration
├── app.js                     # UI controller & damage/regrow logic
├── nca_step_inline.onnx       # Exported model weights
└── embeddings.json            # Class/variant lookup tables
```

## Performance Characteristics

- **Training**: ~200k iterations, single T4 GPU overnight
- **Inference**: ~150 steps @ ~60fps in browser (ONNX Runtime Web)
- **Memory**: 2.1MB model size (inline ONNX)
- **Targets**: 25 distinct morphologies from 10 controllable parameters
