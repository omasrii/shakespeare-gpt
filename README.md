# Shakespeare GPT 

This is a simple character-level GPT model trained on Shakespeare's works. A learning exercise from Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).

## Setup

### Prerequisites
- Python 3.10+

```bash
brew install python # if you don't have it already
```

### Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python train.py
```

## Hyperparameters
- batch_size = 64
- block_size = 256
- learning_rate = 3e-4
- n_embd = 384
- n_layer = 6   
- n_head = 6 
- dropout = 0.2 

## Parameters
~10.8M

## Evaluation Results (from my low-end hardware)
```bash
step 0: train loss 4.2841, val loss 4.2815 | 0.01 mins elapsed
step 1000: train loss 1.7459, val loss 1.8904 | 5.45 mins elapsed
step 2000: train loss 1.4226, val loss 1.6306 | 11.20 mins elapsed
step 3000: train loss 1.3088, val loss 1.5413 | 16.82 mins elapsed
step 4000: train loss 1.2385, val loss 1.5060 | 22.45 mins elapsed
step 4999: train loss 1.1832, val loss 1.4847 | 28.05 mins elapsed
```





